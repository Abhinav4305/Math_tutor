"""Thin wrapper around the Anthropic SDK.

* Structured outputs (`messages.parse` + a Pydantic model) for READER,
  DIAGNOSER and CHECKER, so we never regex-parse model JSON.
* Plain text for TUTOR.
* Server-side refusal fallback is enabled (`fallbacks="default"`), so a rare
  over-cautious refusal is retried on a fallback model inside the same call.
* Every SDK error is mapped to an `LLMError` with a message safe to show a student.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from .config import settings

log = logging.getLogger("seekho.llm")

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    def __init__(self, user_message: str, status: int = 502, detail: str = ""):
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.status = status


class AnthropicLLM:
    def __init__(self) -> None:
        import anthropic

        self._anthropic = anthropic
        # The SDK retries 429/5xx/connection errors itself. One retry only, with per-call
        # timeouts (below), so a stuck API call cannot hold a worker thread for minutes.
        self.client = anthropic.Anthropic(timeout=120.0, max_retries=1)

    # -- helpers -----------------------------------------------------------

    def _call(self, fn, **kwargs):
        a = self._anthropic
        t0 = time.time()
        try:
            resp = fn(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        except a.AuthenticationError as e:
            raise LLMError("The tutor isn't set up correctly right now. Please tell your teacher or try again later.", 503, str(e))
        except a.PermissionDeniedError as e:
            raise LLMError("The tutor isn't set up correctly right now. Please tell your teacher or try again later.", 503, str(e))
        except a.NotFoundError as e:
            raise LLMError("The tutor isn't set up correctly right now. Please tell your teacher or try again later.", 503, str(e))
        except a.RateLimitError as e:
            raise LLMError("The tutor is very busy right now. Please wait a minute and try again.", 429, str(e))
        except a.BadRequestError as e:
            raise LLMError("The tutor could not process that request. Try a clearer photo or a shorter message.", 400, str(e))
        except a.APITimeoutError as e:
            raise LLMError("The tutor took too long to respond. Please try again.", 504, str(e))
        except a.APIStatusError as e:
            raise LLMError("The AI service had a problem. Please try again in a moment.", 502, f"{e.status_code}: {e}")
        except a.APIConnectionError as e:
            raise LLMError("Could not reach the AI service. Check the server's internet connection.", 502, str(e))
        log.info(
            "llm %s model=%s stop=%s in=%s out=%s %.1fs",
            fn.__name__ if hasattr(fn, "__name__") else "call",
            kwargs.get("model"),
            getattr(resp, "stop_reason", None),
            getattr(resp.usage, "input_tokens", None),
            getattr(resp.usage, "output_tokens", None),
            time.time() - t0,
        )
        if resp.stop_reason == "refusal":
            raise LLMError("The tutor couldn't help with this one. Please try a different question.", 422, "refusal")
        if resp.stop_reason == "max_tokens":
            raise LLMError("The tutor's answer was cut off. Please try again.", 502, "max_tokens")
        return resp

    # -- public API --------------------------------------------------------

    def parse(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        output_model: Type[T],
        model: str,
        effort: str = "medium",
        max_tokens: int = 16000,
        timeout: float = 120.0,
    ) -> T:
        resp = self._call(
            self.client.beta.messages.parse,
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_format=output_model,
            output_config={"effort": effort},
            timeout=timeout,
        )
        parsed = getattr(resp, "parsed_output", None)
        if parsed is None:
            raise LLMError("The tutor gave an unreadable answer. Please try again.", 502, "no parsed_output")
        return parsed

    def text(
        self,
        *,
        system: str,
        messages: List[Dict[str, Any]],
        model: str,
        effort: str = "low",
        max_tokens: int = 4000,
        timeout: float = 60.0,
    ) -> str:
        resp = self._call(
            self.client.beta.messages.create,
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},  # the conversation prefix repeats every turn
            timeout=timeout,
        )
        out = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        if not out:
            raise LLMError("The tutor gave an empty reply. Please try again.", 502, "empty text")
        return out


_llm = None


def get_llm():
    """Singleton. SEEKHO_LLM_BACKEND=fake swaps in the scripted stub from tests/ (offline testing only)."""
    global _llm
    if _llm is None:
        if settings.llm_backend == "fake":
            from tests.fake_llm import FakeLLM  # noqa: WPS433 - test-only dependency

            _llm = FakeLLM()
        else:
            _llm = AnthropicLLM()
    return _llm


def set_llm(llm) -> None:
    """Used by tests to inject a stub."""
    global _llm
    _llm = llm

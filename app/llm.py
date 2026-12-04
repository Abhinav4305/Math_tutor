"""Thin wrappers around the model SDKs: Google Gemini (default) and Anthropic.

Both expose the same two calls, so the tutor code does not care which is used:

* `parse()`: structured output validated against a Pydantic model, for READER,
  DIAGNOSER and CHECKER, so we never regex-parse model JSON.
* `text()`: plain text, for TUTOR.

The tutor builds messages in one neutral shape (role user/assistant/system;
content a string or a list of {"type": "text"} / {"type": "image"} blocks with
base64 JPEG data). `GeminiLLM` converts that shape into Gemini `contents`.

Every SDK error is mapped to an `LLMError` with a message safe to show a student.
"""

from __future__ import annotations

import base64
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from .config import gemini_api_key, settings

log = logging.getLogger("seekho.llm")

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    def __init__(self, user_message: str, status: int = 502, detail: str = ""):
        super().__init__(detail or user_message)
        self.user_message = user_message
        self.status = status


class _SetupProblem(Exception):
    pass


_SETUP_MSG = "The tutor isn't set up correctly right now. Please tell your teacher or try again later."
_REFUSAL_MSG = "The tutor couldn't help with this one. Please try a different question."

# Gemini finish reasons that mean the model declined or was blocked.
_GEMINI_BLOCKED = {
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION", "MODEL_ARMOR", "LANGUAGE",
}
# effort -> thinking. Gemini 3+ takes a thinking level; Gemini 2.x takes a token budget.
# "minimal" = (almost) no thinking: fastest, for short conversational turns.
_THINKING_LEVEL = {"minimal": "MINIMAL", "low": "LOW", "medium": "MEDIUM", "high": "HIGH"}
_THINKING_BUDGET = {"minimal": 0, "low": 1024, "medium": 4096, "high": 16384}
# Thinking tokens count against max_output_tokens on Gemini, so add headroom for them.
_THINKING_HEADROOM = {"minimal": 1024, "low": 4096, "medium": 8192, "high": 16384}
_MAX_OUTPUT_TOKENS = 32768


def _to_gemini(messages: List[Dict[str, Any]], types) -> Tuple[List[Any], List[str]]:
    """Neutral messages -> (Gemini contents, extra system instructions).

    Gemini has roles "user" and "model" only. A "system" message in the list (the
    tutor's per-turn instructions) is lifted out and appended to the system
    instruction, so the student's words can never be mistaken for instructions.
    Consecutive turns with the same role are merged into one Content.
    """
    contents: List[Any] = []
    extra_system: List[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if role == "system":
            extra_system.append(content if isinstance(content, str) else
                                "\n".join(b.get("text", "") for b in content if b.get("type") == "text"))
            continue
        g_role = "model" if role == "assistant" else "user"
        parts = []
        if isinstance(content, str):
            parts.append(types.Part.from_text(text=content))
        else:
            for b in content:
                kind = b.get("type")
                if kind == "text":
                    parts.append(types.Part.from_text(text=b["text"]))
                elif kind == "image":
                    src = b["source"]
                    parts.append(types.Part.from_bytes(data=base64.b64decode(src["data"]), mime_type=src["media_type"]))
                else:
                    raise ValueError(f"unsupported content block type: {kind!r}")
        if not parts:
            continue
        if contents and contents[-1].role == g_role:
            contents[-1].parts.extend(parts)
        else:
            contents.append(types.Content(role=g_role, parts=parts))
    return contents, extra_system


class GeminiLLM:
    def __init__(self) -> None:
        from google import genai
        from google.genai import errors, types

        self._types = types
        self._errors = errors
        # One retry on 429/500/502/503, like the Anthropic client. Not on 408/504: a call that
        # already hit its deadline would just double the student's wait. Per-call timeouts
        # are set below, so a stuck API call cannot hold a worker thread for minutes.
        self.client = genai.Client(
            api_key=gemini_api_key() or None,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=2, http_status_codes=[429, 500, 502, 503])
            ),
        )

    # -- helpers -----------------------------------------------------------

    def _config(self, *, system: str, extra_system: List[str], model: str, effort: str, max_tokens: int, timeout: float, **extra):
        t = self._types
        effort = effort if effort in _THINKING_LEVEL else "medium"
        if model.startswith("gemini-2"):
            thinking = t.ThinkingConfig(thinking_budget=_THINKING_BUDGET[effort])
        else:
            thinking = t.ThinkingConfig(thinking_level=_THINKING_LEVEL[effort])
        sys_text = "\n\n".join([system] + [x for x in extra_system if x])
        return t.GenerateContentConfig(
            system_instruction=sys_text,
            max_output_tokens=min(max_tokens + _THINKING_HEADROOM[effort], _MAX_OUTPUT_TOKENS),
            thinking_config=thinking,
            http_options=t.HttpOptions(timeout=int(timeout * 1000)),
            **extra,
        )

    def _generate(self, model: str, contents: List[Any], config_kwargs: Dict[str, Any], extra_system: List[str]):
        config = self._config(model=model, extra_system=extra_system, **config_kwargs)
        try:
            return self.client.models.generate_content(model=model, contents=contents, config=config)
        except self._errors.APIError as e:
            # Not every model accepts MINIMAL thinking: fall back to LOW once rather than fail the turn.
            if getattr(e, "code", None) == 400 and config_kwargs.get("effort") == "minimal" and "thinking" in str(e).lower():
                log.info("model %s rejects minimal thinking, using low", model)
                config = self._config(model=model, extra_system=extra_system, **{**config_kwargs, "effort": "low"})
                return self.client.models.generate_content(model=model, contents=contents, config=config)
            raise

    def _call(self, *, model: str, messages: List[Dict[str, Any]], config_kwargs: Dict[str, Any]):
        contents, extra_system = _to_gemini(messages, self._types)
        errors = self._errors
        t0 = time.time()
        try:
            resp = self._generate(model, contents, config_kwargs, extra_system)
        except errors.APIError as e:
            code = getattr(e, "code", None) or 0
            text = f"{code} {getattr(e, 'status', '')}: {getattr(e, 'message', '') or e}"
            # An invalid key comes back as 400 INVALID_ARGUMENT "API key not valid".
            if code in (401, 403, 404) or (code == 400 and "api key" in text.lower()):
                raise LLMError(_SETUP_MSG, 503, text)
            if code == 429:
                raise LLMError("The tutor is very busy right now. Please wait a minute and try again.", 429, text)
            if code == 503:  # "model is currently experiencing high demand"
                raise LLMError("The tutor is very busy right now. Please wait a minute and try again.", 503, text)
            if code in (408, 504):
                raise LLMError("The tutor took too long to respond. Please try again.", 504, text)
            if 400 <= code < 500:
                raise LLMError("The tutor could not process that request. Try a clearer photo or a shorter message.", 400, text)
            raise LLMError("The AI service had a problem. Please try again in a moment.", 502, text)
        except Exception as e:  # transport errors (httpx/httpx2), raised outside errors.APIError
            name = type(e).__name__
            if "Timeout" in name:
                raise LLMError("The tutor took too long to respond. Please try again.", 504, f"{name}: {e}")
            if any(k in name for k in ("Connect", "Transport", "Network", "Protocol")):
                raise LLMError("Could not reach the AI service. Check the server's internet connection.", 502, f"{name}: {e}")
            raise

        usage = getattr(resp, "usage_metadata", None)
        cand = (resp.candidates or [None])[0]
        finish = getattr(getattr(cand, "finish_reason", None), "name", None) or str(getattr(cand, "finish_reason", None))
        log.info(
            "llm gemini model=%s finish=%s in=%s out=%s think=%s %.1fs",
            model, finish,
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
            getattr(usage, "thoughts_token_count", None),
            time.time() - t0,
        )
        feedback = getattr(resp, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMError(_REFUSAL_MSG, 422, f"prompt blocked: {feedback.block_reason}")
        if cand is None:
            raise LLMError("The tutor gave an empty reply. Please try again.", 502, "no candidates")
        if finish in _GEMINI_BLOCKED:
            raise LLMError(_REFUSAL_MSG, 422, f"finish_reason={finish}")
        if finish == "MAX_TOKENS":
            raise LLMError("The tutor's answer was cut off. Please try again.", 502, "max_tokens")
        parts = getattr(getattr(cand, "content", None), "parts", None) or []
        return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()

    # -- public API --------------------------------------------------------

    def check_setup(self, models: List[str]) -> Optional[str]:
        errors = self._errors

        def definitive(e: Exception) -> bool:
            code = getattr(e, "code", 0) or 0
            return code in (401, 403, 404) or (code == 400 and "api key" in str(e).lower())

        def lookup(m: str) -> None:
            try:
                self.client.models.get(model=m, config=self._types.GetModelConfig(
                    http_options=self._types.HttpOptions(timeout=10000)))
            except errors.APIError as e:
                if definitive(e):
                    raise _SetupProblem(str(e)) from e
                raise

        return _check_models(lookup, (_SetupProblem,), models)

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
        raw = self._call(
            model=model,
            messages=messages,
            config_kwargs=dict(
                system=system, effort=effort, max_tokens=max_tokens, timeout=timeout,
                response_mime_type="application/json",
                response_json_schema=output_model.model_json_schema(),
            ),
        )
        if not raw:
            raise LLMError("The tutor gave an unreadable answer. Please try again.", 502, "empty JSON")
        try:
            return output_model.model_validate_json(raw)
        except ValueError as e:  # pydantic.ValidationError is a ValueError
            raise LLMError("The tutor gave an unreadable answer. Please try again.", 502, f"invalid JSON: {e}"[:500])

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
        # No explicit cache_control: Gemini caches repeated prompt prefixes implicitly.
        out = self._call(
            model=model,
            messages=messages,
            config_kwargs=dict(system=system, effort=effort, max_tokens=max_tokens, timeout=timeout),
        )
        if not out:
            raise LLMError("The tutor gave an empty reply. Please try again.", 502, "empty text")
        return out


def _check_models(lookup, auth_errors, models) -> Optional[str]:
    """Look each model up (free: no generation quota). Returns a problem only if the
    service definitively rejects the key or the model name; network trouble is not a verdict."""
    for m in dict.fromkeys(models):
        try:
            lookup(m)
        except auth_errors as e:
            return f"{m}: {e}"[:300]
        except Exception as e:  # noqa: BLE001 - offline, timeout, 5xx: cannot tell, so do not block
            log.warning("could not verify model %s at startup (%s: %s)", m, type(e).__name__, str(e)[:200])
    return None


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

    def check_setup(self, models: List[str]) -> Optional[str]:
        a = self._anthropic
        return _check_models(
            lambda m: self.client.models.retrieve(m, timeout=10.0),
            (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError),
            models,
        )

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
            output_config={"effort": "low" if effort == "minimal" else effort},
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
            output_config={"effort": "low" if effort == "minimal" else effort},
            cache_control={"type": "ephemeral"},  # the conversation prefix repeats every turn
            timeout=timeout,
        )
        out = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        if not out:
            raise LLMError("The tutor gave an empty reply. Please try again.", 502, "empty text")
        return out


_llm = None
_setup_problem: Optional[str] = None  # set at startup if the key or model was rejected


def setup_problem() -> Optional[str]:
    return _setup_problem


def verify_setup() -> Optional[str]:
    """Called once at startup. Checks the key and model names without using generation quota."""
    global _setup_problem
    llm = get_llm()
    check = getattr(llm, "check_setup", None)
    _setup_problem = check([settings.model, settings.chat_model]) if check else None
    return _setup_problem


def get_llm():
    """Singleton. SEEKHO_LLM_BACKEND picks gemini (default) or anthropic;
    fake swaps in the scripted stub from tests/ (offline testing only)."""
    global _llm
    if _llm is None:
        if settings.llm_backend == "fake":
            from tests.fake_llm import FakeLLM  # noqa: WPS433 - test-only dependency

            _llm = FakeLLM()
        elif settings.llm_backend == "anthropic":
            _llm = AnthropicLLM()
        else:
            _llm = GeminiLLM()
    return _llm


def set_llm(llm) -> None:
    """Used by tests to inject a stub."""
    global _llm
    _llm = llm

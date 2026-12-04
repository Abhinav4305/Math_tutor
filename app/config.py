"""Runtime configuration, read once from environment variables.

Nothing secret lives in this file. The API key is read from the environment
(GEMINI_API_KEY or GOOGLE_API_KEY for Gemini, ANTHROPIC_API_KEY for Anthropic);
we only check whether it is present so the UI can tell the user clearly when
the server is not configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def gemini_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# "gemini" (default), "anthropic", or "fake" (scripted stub used by tests / offline UI dev only).
_BACKEND = os.environ.get("SEEKHO_LLM_BACKEND", "gemini").strip().lower()
# gemini-2.5-flash is retired: Google now silently serves gemini-3.5-flash-lite for that name,
# so we name the model that actually answers.
_DEFAULT_MODEL = {"anthropic": "claude-opus-5-5"}.get(_BACKEND, "gemini-3.5-flash-lite")
_EFFORTS = ("minimal", "low", "medium", "high")


def _effort(name: str, default: str) -> str:
    value = os.environ.get(name, default).strip().lower()
    return value if value in _EFFORTS else default


@dataclass(frozen=True)
class Settings:
    # Model used for reading the photo and diagnosing the attempt (accuracy matters most).
    model: str = os.environ.get("SEEKHO_MODEL", _DEFAULT_MODEL)
    # Model used for every chat turn (checker + tutor). Same model by default;
    # point it at a faster model if latency matters more than quality.
    chat_model: str = os.environ.get("SEEKHO_CHAT_MODEL", os.environ.get("SEEKHO_MODEL", _DEFAULT_MODEL))
    llm_backend: str = _BACKEND
    # How hard the model thinks at each stage: minimal / low / medium / high.
    # More thinking = slower; reading and diagnosis need accuracy, chat turns need speed.
    read_effort: str = _effort("SEEKHO_EFFORT_READ", "medium")
    diagnose_effort: str = _effort("SEEKHO_EFFORT_DIAGNOSE", "high")
    checker_effort: str = _effort("SEEKHO_EFFORT_CHECKER", "low")
    tutor_effort: str = _effort("SEEKHO_EFFORT_TUTOR", "low")

    max_upload_mb: int = _int("SEEKHO_MAX_UPLOAD_MB", 10)
    max_images: int = _int("SEEKHO_MAX_IMAGES", 3)
    # Long side the image is resized to before it is sent to the model.
    image_long_side: int = _int("SEEKHO_IMAGE_LONG_SIDE", 1568)
    # Largest photo accepted, in megapixels (current phones: 12-50 MP).
    max_megapixels: int = _int("SEEKHO_MAX_MEGAPIXELS", 50)

    session_ttl_seconds: int = _int("SEEKHO_SESSION_TTL", 2 * 60 * 60)
    max_sessions: int = _int("SEEKHO_MAX_SESSIONS", 1000)
    # A session idle for this long may be evicted to make room; active students never are.
    evict_idle_seconds: int = _int("SEEKHO_EVICT_IDLE", 15 * 60)
    max_turns_per_session: int = _int("SEEKHO_MAX_TURNS", 40)
    max_message_chars: int = _int("SEEKHO_MAX_MESSAGE_CHARS", 1500)

    # Model-calling requests per client IP per 10 minutes. A whole class often shares
    # one school IP (NAT), so this is generous; each session is also capped by max_turns.
    rate_limit_per_10min: int = _int("SEEKHO_RATE_LIMIT", 600)
    # Model pipelines that may run at once, and how many more may wait in the queue.
    llm_workers: int = _int("SEEKHO_LLM_WORKERS", 32)
    llm_queue: int = _int("SEEKHO_LLM_QUEUE", 64)
    # Trust X-Forwarded-For only when running behind your own reverse proxy.
    trust_proxy: bool = os.environ.get("SEEKHO_TRUST_PROXY") == "1"

    # Seconds a single SymPy check may run before it is killed (grows a little per line).
    sympy_timeout: float = float(os.environ.get("SEEKHO_SYMPY_TIMEOUT", "4"))

    @property
    def llm_configured(self) -> bool:
        if self.llm_backend == "fake":
            return True
        if self.llm_backend == "anthropic":
            return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        return bool(gemini_api_key())

    @property
    def max_request_bytes(self) -> int:
        return (self.max_upload_mb * self.max_images + 1) * 1024 * 1024


settings = Settings()

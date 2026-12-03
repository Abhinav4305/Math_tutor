"""Runtime configuration, read once from environment variables.

Nothing secret lives in this file. The Anthropic API key is read by the SDK
from ANTHROPIC_API_KEY; we only check whether it is present so the UI can
tell the user clearly when the server is not configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Model used for reading the photo and diagnosing the attempt (accuracy matters most).
    model: str = os.environ.get("SEEKHO_MODEL", "claude-opus-5-5")
    # Model used for every chat turn (checker + tutor). Same model by default;
    # point it at a faster model if latency matters more than quality.
    chat_model: str = os.environ.get("SEEKHO_CHAT_MODEL", os.environ.get("SEEKHO_MODEL", "claude-opus-5-5"))
    # "anthropic" (real model) or "fake" (scripted stub used by tests / offline UI dev only).
    llm_backend: str = os.environ.get("SEEKHO_LLM_BACKEND", "anthropic")

    max_upload_mb: int = _int("SEEKHO_MAX_UPLOAD_MB", 10)
    max_images: int = _int("SEEKHO_MAX_IMAGES", 3)
    # Long side the image is resized to before it is sent to the model.
    image_long_side: int = _int("SEEKHO_IMAGE_LONG_SIDE", 1568)

    session_ttl_seconds: int = _int("SEEKHO_SESSION_TTL", 2 * 60 * 60)
    max_sessions: int = _int("SEEKHO_MAX_SESSIONS", 500)
    max_turns_per_session: int = _int("SEEKHO_MAX_TURNS", 40)
    max_message_chars: int = _int("SEEKHO_MAX_MESSAGE_CHARS", 1500)

    # Model-calling requests allowed per client IP in a rolling 10-minute window.
    rate_limit_per_10min: int = _int("SEEKHO_RATE_LIMIT", 60)

    # Seconds a single SymPy check may run before it is killed.
    sympy_timeout: float = float(os.environ.get("SEEKHO_SYMPY_TIMEOUT", "4"))

    @property
    def llm_configured(self) -> bool:
        if self.llm_backend == "fake":
            return True
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


settings = Settings()

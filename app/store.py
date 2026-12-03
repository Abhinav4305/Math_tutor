"""In-memory session store and a per-IP rate limiter.

Deliberately simple for a prototype: one process, no database. Photos of
minors are kept only in memory and only while the session lives (default
2 hours). Nothing is written to disk.

Limits (documented in the README): sessions are lost on restart, and this
does not work across several server processes. Production would use Redis
or a database.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

from .config import settings
from .images import ProcessedImage
from .schemas import Diagnosis, ReadResult


@dataclass
class TutorState:
    # awaiting_confirm -> fixing -> explain_back -> continue -> done
    # (or correct / not_gradable as terminal states)
    stage: str = "awaiting_confirm"
    rung: int = 0  # 0 LOCATE .. 4 SHOW_STEP, for the current error
    focus_line: Optional[int] = None
    focus_text: str = ""
    step_revealed: bool = False
    partial_count: int = 0
    off_topic_count: int = 0
    stuck_turns: int = 0  # total non-progress turns (telemetry for the UI)
    continue_rung: int = 0  # escalation while working on the steps after the fix
    next_step_hint: str = ""
    last_move: str = ""


@dataclass
class Session:
    id: str
    created: float
    last_used: float
    language: str = "english"
    images: List[ProcessedImage] = field(default_factory=list)
    read: Optional[ReadResult] = None
    problem_statement: str = ""
    lines: List[Dict[str, Any]] = field(default_factory=list)  # confirmed lines
    diagnosis: Optional[Diagnosis] = None
    diagnosis_attempts: List[Dict[str, Any]] = field(default_factory=list)  # audit trail
    verification: Dict[str, Any] = field(default_factory=dict)
    state: TutorState = field(default_factory=TutorState)
    history: List[Dict[str, str]] = field(default_factory=list)  # {"role": "tutor"|"student", "text": ...}
    turns: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def _evict(self, now: float) -> None:
        expired = [sid for sid, s in self._sessions.items() if now - s.last_used > settings.session_ttl_seconds]
        for sid in expired:
            del self._sessions[sid]
        while len(self._sessions) > settings.max_sessions:
            self._sessions.popitem(last=False)  # least recently used

    def create(self) -> Session:
        now = time.time()
        s = Session(id=uuid.uuid4().hex, created=now, last_used=now)
        with self._lock:
            self._sessions[s.id] = s
            self._evict(now)
        return s

    def get(self, sid: str) -> Optional[Session]:
        now = time.time()
        with self._lock:
            self._evict(now)
            s = self._sessions.get(sid)
            if s:
                s.last_used = now
                self._sessions.move_to_end(sid)
            return s

    def delete(self, sid: str) -> None:
        with self._lock:
            self._sessions.pop(sid, None)

    def __len__(self) -> int:
        return len(self._sessions)


class RateLimiter:
    """Sliding 10-minute window per client key. Counts only model-calling requests."""

    WINDOW = 600.0

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, cost: int = 1) -> bool:
        now = time.time()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > self.WINDOW:
                q.popleft()
            if len(q) + cost > settings.rate_limit_per_10min:
                return False
            for _ in range(cost):
                q.append(now)
            if len(self._hits) > 10_000:  # bound memory under IP churn
                for k in [k for k, v in self._hits.items() if not v][:5000]:
                    del self._hits[k]
            return True


store = SessionStore()
limiter = RateLimiter()

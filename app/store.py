"""In-memory session store and a per-IP rate limiter.

Deliberately simple for a prototype: one process, no database. Photos of
minors are kept only in memory and only while the session lives (default
2 hours). Nothing is written to disk by the app.

Stress-test fixes:
  * A student who is still active is never evicted. When the store is full,
    only sessions idle for 15+ minutes are dropped; if none are, a NEW session
    gets a friendly "busy" message instead of kicking out someone mid-lesson.
  * The rate limiter purges empty buckets once a minute, so memory stays
    bounded and requests never scan the whole table.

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


class StoreFull(RuntimeError):
    pass


@dataclass
class TutorState:
    # awaiting_confirm -> fixing -> explain_back -> continue -> done
    # (or correct / not_gradable as terminal states)
    stage: str = "awaiting_confirm"
    rung: int = 0  # 0 LOCATE .. 4 SHOW_STEP, for the current error
    focus_line: Optional[int] = None
    focus_text: str = ""
    step_revealed: bool = False  # the corrected line for the CURRENT error was shown
    step_shown_ever: bool = False  # the original corrected line has been shown at some point
    partial_count: int = 0
    off_topic_count: int = 0
    dispute_count: int = 0
    stuck_turns: int = 0  # total non-progress turns
    continue_rung: int = 0  # escalation while working on the steps after the fix
    max_rung_turns: int = 0  # turns spent at the top of the continue ladder
    what_next_asked: bool = False  # "what next?" answered once at this step without escalating
    next_step_hint: str = ""
    answer_reached: bool = False  # student stated the right answer before fixing the line
    pending_errors: List[Dict[str, Any]] = field(default_factory=list)  # other independent mistakes in the photo
    solved_by_student: bool = False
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
    overrides: List[str] = field(default_factory=list)  # where SymPy overruled the model
    state: TutorState = field(default_factory=TutorState)
    history: List[Dict[str, str]] = field(default_factory=list)  # {"role": "tutor"|"student", "text": ..., "move": ...}
    turns: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self) -> None:
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def _evict_expired(self, now: float) -> None:
        for sid in [sid for sid, s in self._sessions.items() if now - s.last_used > settings.session_ttl_seconds]:
            del self._sessions[sid]

    def create(self) -> Session:
        now = time.time()
        with self._lock:
            self._evict_expired(now)
            if len(self._sessions) >= settings.max_sessions:
                # Drop the least recently used IDLE sessions only.
                for sid, s in list(self._sessions.items()):
                    if len(self._sessions) < settings.max_sessions:
                        break
                    if now - s.last_used > settings.evict_idle_seconds and not s.lock.locked():
                        del self._sessions[sid]
            if len(self._sessions) >= settings.max_sessions:
                raise StoreFull()
            s = Session(id=uuid.uuid4().hex, created=now, last_used=now)
            self._sessions[s.id] = s
        return s

    def get(self, sid: str) -> Optional[Session]:
        now = time.time()
        with self._lock:
            s = self._sessions.get(sid)
            if s and now - s.last_used > settings.session_ttl_seconds:
                del self._sessions[sid]
                return None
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
        self._last_purge = time.time()

    def _purge(self, now: float) -> None:
        for k in list(self._hits):
            q = self._hits[k]
            while q and now - q[0] > self.WINDOW:
                q.popleft()
            if not q:
                del self._hits[k]
        self._last_purge = now

    def allow(self, key: str, cost: int = 1) -> bool:
        now = time.time()
        with self._lock:
            if now - self._last_purge > 60:
                self._purge(now)
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > self.WINDOW:
                q.popleft()
            if len(q) + cost > settings.rate_limit_per_10min:
                return False
            for _ in range(cost):
                q.append(now)
            return True

    def __len__(self) -> int:
        return len(self._hits)


store = SessionStore()
limiter = RateLimiter()

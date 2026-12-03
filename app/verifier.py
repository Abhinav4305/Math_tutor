"""Run SymPy checks in a sandboxed child process with a hard timeout.

SymPy can hang or eat memory on hostile or simply unlucky input
(e.g. 9^9^9^9). A thread cannot be killed in Python, so each check runs in a
short-lived child process with a memory cap and a CPU cap. It is killed if it
does not finish in time.

Stress-test fixes:
  * The child streams PARTIAL results after every stage/line, so a timeout
    keeps everything checked so far instead of losing it all.
  * Each line has its own alarm inside the child (see verifier_core._alarm),
    and the wall-clock budget grows with the number of lines (capped).
  * At most one sandbox per CPU runs at once (a burst of students no longer
    starves every check into a timeout); extra checks wait briefly, else degrade.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time
from typing import Any, Dict, Optional

from .config import settings

log = logging.getLogger("seekho.verifier")

_METHOD = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
_ctx = mp.get_context(_METHOD)
if _METHOD == "forkserver":
    # Import SymPy once in the fork server so each check forks in milliseconds.
    _ctx.set_forkserver_preload(["app.verifier_core"])

_SLOTS = threading.BoundedSemaphore(max(2, os.cpu_count() or 2))


def _child(conn, fn_name: str, payload: Dict[str, Any], cpu_seconds: int) -> None:  # pragma: no cover - runs in child
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except Exception:
        pass  # non-POSIX platforms: the parent-side timeout still applies
    try:
        from app.verifier_core import ENTRY_POINTS

        def emit(partial):
            try:
                conn.send({"partial": True, "result": dict(partial)})
            except Exception:
                pass

        conn.send({"ok": True, "result": ENTRY_POINTS[fn_name](payload, emit)})
    except MemoryError:
        conn.send({"ok": False, "error": "memory limit"})
    except Exception as exc:
        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        conn.close()


def budget_for(payload: Dict[str, Any]) -> float:
    """Wall-clock budget: base + a little per line, capped."""
    lines = len(payload.get("step_sympy") or [])
    return min(settings.sympy_timeout + 0.75 * lines, 20.0)


def run_check(fn_name: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
    """Returns {"ok": True, "result": {...}, "partial": bool} or {"ok": False, "error": "..."}; never raises."""
    timeout = timeout or settings.sympy_timeout
    if not _SLOTS.acquire(timeout=min(timeout, 5.0)):
        log.warning("sympy sandbox busy, skipping %s", fn_name)
        return {"ok": False, "error": "busy"}
    try:
        parent, child = _ctx.Pipe(duplex=False)
        proc = _ctx.Process(target=_child, args=(child, fn_name, payload, int(timeout) + 2), daemon=True)
        proc.start()
        child.close()
        last_partial = None
        deadline = time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not parent.poll(remaining):
                    break
                msg = parent.recv()
                if msg.get("partial"):
                    last_partial = msg["result"]
                    continue
                return msg
            log.warning("sympy check %s timed out after %.1fs", fn_name, timeout)
            if last_partial is not None:
                return {"ok": True, "result": last_partial, "partial": True}
            return {"ok": False, "error": "timeout"}
        except EOFError:
            log.warning("sympy sandbox process for %s died (exit code %s)", fn_name, proc.exitcode)
            if last_partial is not None:
                return {"ok": True, "result": last_partial, "partial": True}
            return {"ok": False, "error": "checker process died"}
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join(1)
            parent.close()
    except Exception as exc:  # e.g. cannot fork under extreme load
        log.exception("sympy sandbox failure")
        return {"ok": False, "error": f"sandbox: {type(exc).__name__}"}
    finally:
        _SLOTS.release()

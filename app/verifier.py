"""Run SymPy checks in a sandboxed child process with a hard timeout.

SymPy can hang or eat memory on hostile or simply unlucky input
(e.g. 9^9^9^9). A thread cannot be killed in Python, so each check runs in a
short-lived child process. The child gets a memory cap and a CPU cap and is
killed if it does not answer in time. The tutor then carries on without the
symbolic check: it degrades, it does not crash.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
from typing import Any, Dict

from .config import settings

log = logging.getLogger("seekho.verifier")

_METHOD = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
_ctx = mp.get_context(_METHOD)
if _METHOD == "forkserver":
    # Import SymPy once in the fork server so each check forks in milliseconds.
    _ctx.set_forkserver_preload(["app.verifier_core"])


def _child(conn, fn_name: str, payload: Dict[str, Any], cpu_seconds: int) -> None:  # pragma: no cover - runs in child
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except Exception:
        pass  # non-POSIX platforms: the parent-side timeout still applies
    try:
        from app.verifier_core import ENTRY_POINTS

        conn.send({"ok": True, "result": ENTRY_POINTS[fn_name](payload)})
    except MemoryError:
        conn.send({"ok": False, "error": "memory limit"})
    except Exception as exc:
        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]})
    finally:
        conn.close()


def run_check(fn_name: str, payload: Dict[str, Any], timeout: float | None = None) -> Dict[str, Any]:
    """Returns {"ok": bool, "result": {...}} or {"ok": False, "error": "..."}; never raises."""
    timeout = timeout or settings.sympy_timeout
    try:
        parent, child = _ctx.Pipe(duplex=False)
        proc = _ctx.Process(target=_child, args=(child, fn_name, payload, int(timeout) + 1), daemon=True)
        proc.start()
        child.close()
        try:
            if parent.poll(timeout):
                return parent.recv()
            log.warning("sympy check %s timed out after %.1fs", fn_name, timeout)
            return {"ok": False, "error": "timeout"}
        except EOFError:
            return {"ok": False, "error": "checker process died"}
        finally:
            if proc.is_alive():
                proc.kill()
            proc.join(1)
            parent.close()
    except Exception as exc:  # e.g. cannot fork under extreme load
        log.exception("sympy sandbox failure")
        return {"ok": False, "error": f"sandbox: {type(exc).__name__}"}

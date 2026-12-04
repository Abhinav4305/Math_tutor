"""HTTP API + static frontend.

Routes
  GET    /                                   the web app
  GET    /api/health                         is the server configured?
  POST   /api/sessions                       upload 1-3 photos -> transcript to confirm
  GET    /api/sessions/{id}                  resume after a page refresh
  GET    /api/sessions/{id}/images/{i}       the processed photo (for highlighting)
  POST   /api/sessions/{id}/confirm          confirmed transcript -> diagnosis + first tutor message
  POST   /api/sessions/{id}/messages         student reply (text and/or photo) -> tutor reply
  POST   /api/sessions/{id}/language         switch reply language
  DELETE /api/sessions/{id}                  forget the session (and its photos)

Stress-test fixes in this file:
  * Model pipelines run on their own bounded thread pool with a queue limit.
    Page loads, static files and health checks no longer wait behind slow model
    calls; when the queue is full, students get a clear "busy" message at once.
  * Request bodies larger than the upload limit are refused BEFORE they are
    spooled to disk (Content-Length check + streaming byte counter).
  * The per-session lock is taken before any image decoding or rate-limit spend.
  * gzip + caching for static assets; no /openapi.json; /api/health reveals no counts.
  * Client IP: run with `python run.py`, which only trusts X-Forwarded-For when
    SEEKHO_TRUST_PROXY=1 (plain uvicorn trusts it from localhost by default).
"""

from __future__ import annotations

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.gzip import GZipMiddleware

from .config import settings
from .images import ImageRejected, process_upload
from .llm import LLMError, setup_problem, verify_setup
from .schemas import ConfirmRequest, LanguageRequest
from .store import StoreFull, limiter, store
from .tutor import (
    change_language,
    confirm_and_diagnose,
    handle_student_message,
    public_diagnosis,
    public_read,
    public_state,
    read_photos,
    resume_payload,
)
from .verifier import run_check

logging.basicConfig(level=os.environ.get("SEEKHO_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("seekho")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_llm_pool: Optional[ThreadPoolExecutor] = None  # created at startup (lifespan)
_llm_slots = asyncio.Semaphore(settings.llm_workers + settings.llm_queue)


def _pool() -> ThreadPoolExecutor:
    global _llm_pool
    if _llm_pool is None:
        _llm_pool = ThreadPoolExecutor(max_workers=settings.llm_workers, thread_name_prefix="llm")
    return _llm_pool


class Busy(Exception):
    pass


async def run_llm(fn, *args):
    """Run a model-calling pipeline on the dedicated pool; refuse at once if the queue is full."""
    if _llm_slots.locked():
        raise Busy()
    async with _llm_slots:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_pool(), partial(fn, *args))


async def _verify_llm() -> None:
    """Check the API key and model names once, in the background (no generation quota used)."""
    try:
        problem = await run_in_threadpool(verify_setup)
    except Exception as e:  # noqa: BLE001 - never let the check take the server down
        log.warning("model setup check failed to run: %s", e)
        return
    if problem:
        log.error("model setup rejected by %s: %s. Fix the key or model in .env and restart.", settings.llm_backend, problem)
    else:
        log.info("model setup ok: key accepted, models %s found", ", ".join(dict.fromkeys([settings.model, settings.chat_model])))


def _llm_ready() -> bool:
    return settings.llm_configured and setup_problem() is None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _llm_pool
    _pool()
    # Start the SymPy fork server now so the first student does not wait for it.
    await run_in_threadpool(run_check, "compare_answers", {"student_answer": [], "reference_answer": []}, 20)
    log.info("ready: backend=%s model=%s chat_model=%s llm_configured=%s", settings.llm_backend, settings.model, settings.chat_model, settings.llm_configured)
    check_task = asyncio.create_task(_verify_llm()) if settings.llm_configured else None
    yield
    if check_task is not None:
        check_task.cancel()
    if _llm_pool is not None:
        _llm_pool.shutdown(wait=False, cancel_futures=True)
        _llm_pool = None


app = FastAPI(title="Seekho Maths Tutor", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# Cross-cutting concerns
# ---------------------------------------------------------------------------

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "font-src 'self' data:; "
    "img-src 'self' blob: data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


class BodyLimit:
    """Pure-ASGI middleware: reject oversized request bodies before anything spools them."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            declared = 0
        if declared > self.limit:
            return await self._reject(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    raise _TooLarge()
            return msg

        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await self._reject(send)

    async def _reject(self, send):
        body = b'{"error":"That upload is too large. Please send smaller photos (up to 10 MB each)."}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _TooLarge(BaseException):
    """BaseException on purpose: FastAPI turns ordinary exceptions raised while parsing a
    body into a generic 400; this must reach BodyLimit so the client gets a clear 413."""


app.add_middleware(BodyLimit, limit=settings.max_request_bytes)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = CSP
    path = request.url.path
    if path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-store")
    elif path.startswith("/static/vendor/") or path.startswith("/static/samples/"):
        resp.headers["Cache-Control"] = "public, max-age=604800"
    elif path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def _error(status: int, message: str, code: str = "") -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message, "code": code or str(status)})


@app.exception_handler(LLMError)
async def _llm_error(_: Request, exc: LLMError):
    log.warning("LLMError %s: %s", exc.status, exc)
    return _error(exc.status, exc.user_message)


@app.exception_handler(ImageRejected)
async def _image_error(_: Request, exc: ImageRejected):
    return _error(400, str(exc))


@app.exception_handler(Busy)
async def _busy(_: Request, exc: Busy):
    return _error(503, "The tutor is helping a lot of students right now. Please try again in a minute.", "busy")


@app.exception_handler(StoreFull)
async def _full(_: Request, exc: StoreFull):
    return _error(503, "The tutor is helping a lot of students right now. Please try again in a few minutes.", "busy")


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    return _error(422, "Some of the information sent was missing or too long. Please check and try again.")


@app.exception_handler(Exception)
async def _unexpected(_: Request, exc: Exception):
    log.exception("unexpected error")
    return _error(500, "Something went wrong on our side. Please try again.")


def _client_key(request: Request) -> str:
    # request.client is the real peer unless the server was started with proxy headers
    # enabled (run.py does that only when SEEKHO_TRUST_PROXY=1).
    return request.client.host if request.client else "unknown"


def _rate_limit(request: Request, cost: int = 1) -> Optional[JSONResponse]:
    if not limiter.allow(_client_key(request), cost):
        return _error(429, "You're going a bit fast. Please wait a few minutes before trying again.", "rate_limited")
    return None


def _require_llm() -> Optional[JSONResponse]:
    if settings.llm_configured and setup_problem():
        return _error(503, "The tutor isn't set up yet. Please try again later.", "not_configured")
    if not settings.llm_configured:
        log.error(
            "API key is not set for backend %r (%s)",
            settings.llm_backend,
            "ANTHROPIC_API_KEY" if settings.llm_backend == "anthropic" else "GEMINI_API_KEY or GOOGLE_API_KEY",
        )
        return _error(503, "The tutor isn't set up yet. Please try again later.", "not_configured")
    return None


async def _read_upload(f: UploadFile) -> bytes:
    limit = settings.max_upload_mb * 1024 * 1024
    data = await f.read(limit + 1)
    if len(data) > limit:
        raise ImageRejected(f"That photo is larger than {settings.max_upload_mb} MB. Please upload a smaller one.")
    return data


def _get_session(sid: str):
    s = store.get(sid)
    if s is None:
        return None, _error(404, "This session has expired. Please upload your photo again.", "expired")
    return s, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health():
    return {"ok": True, "llm_configured": _llm_ready(), "backend": settings.llm_backend}


@app.post("/api/sessions")
async def create_session(
    request: Request,
    images: List[UploadFile] = File(...),
    language: str = Form("english"),
):
    if err := _require_llm():
        return err
    if not images:
        return _error(400, "Please choose at least one photo.")
    if len(images) > settings.max_images:
        return _error(400, f"Please upload at most {settings.max_images} photos (question + working).")
    if err := _rate_limit(request):
        return err
    if language not in ("english", "hindi", "hinglish"):
        language = "english"

    processed = []
    for f in images:
        raw = await _read_upload(f)
        processed.append(await run_in_threadpool(process_upload, raw, settings.image_long_side))

    session = store.create()
    session.images = processed
    session.language = language
    try:
        result = await run_llm(read_photos, session)
    except Exception:
        store.delete(session.id)  # do not keep photos for a session the student never sees
        raise
    return {
        "session_id": session.id,
        "images": [
            {"url": f"/api/sessions/{session.id}/images/{i}", "width": im.width, "height": im.height}
            for i, im in enumerate(processed)
        ],
        "read": public_read(result),
    }


@app.get("/api/sessions/{sid}")
async def get_session(sid: str):
    s, err = _get_session(sid)
    if err:
        return err
    return resume_payload(s)


@app.get("/api/sessions/{sid}/images/{index}")
async def get_image(sid: str, index: int):
    s, err = _get_session(sid)
    if err:
        return err
    if not 0 <= index < len(s.images):
        return _error(404, "No such image.")
    return Response(s.images[index].jpeg_bytes, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@app.post("/api/sessions/{sid}/confirm")
async def confirm(sid: str, body: ConfirmRequest, request: Request):
    if err := _require_llm():
        return err
    s, err = _get_session(sid)
    if err:
        return err
    if not s.lock.acquire(blocking=False):
        return _error(409, "Still working on your last request. Please wait a moment.", "busy_session")
    try:
        if err := _rate_limit(request, cost=2):
            return err
        return await run_llm(confirm_and_diagnose, s, body)
    finally:
        s.lock.release()


@app.post("/api/sessions/{sid}/messages")
async def message(
    sid: str,
    request: Request,
    text: str = Form(""),
    image: Optional[UploadFile] = File(None),
):
    if err := _require_llm():
        return err
    s, err = _get_session(sid)
    if err:
        return err
    text = (text or "").strip()
    if len(text) > settings.max_message_chars:
        return _error(400, f"That message is too long. Please keep it under {settings.max_message_chars} characters.")
    has_image = image is not None and bool(image.filename)
    if not text and not has_image:
        return _error(400, "Type a reply or attach a photo of your new working.")
    if not s.lock.acquire(blocking=False):
        return _error(409, "Still working on your last message. Please wait a moment.", "busy_session")
    try:
        if err := _rate_limit(request):
            return err
        img = None
        if has_image:
            img = await run_in_threadpool(process_upload, await _read_upload(image), settings.image_long_side)
        return await run_llm(handle_student_message, s, text, img)
    finally:
        s.lock.release()


@app.post("/api/sessions/{sid}/language")
async def set_language(sid: str, body: LanguageRequest):
    s, err = _get_session(sid)
    if err:
        return err
    change_language(s, body.language)
    return {"state": public_state(s), "diagnosis": public_diagnosis(s)}


@app.delete("/api/sessions/{sid}")
async def delete_session(sid: str):
    store.delete(sid)
    return {"ok": True}

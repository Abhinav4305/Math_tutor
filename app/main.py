"""HTTP API + static frontend.

Routes
  GET    /                                   the web app
  GET    /api/health                         is the server configured?
  POST   /api/sessions                       upload 1-3 photos -> transcript to confirm
  GET    /api/sessions/{id}/images/{i}       the processed photo (for highlighting)
  POST   /api/sessions/{id}/confirm          confirmed transcript -> diagnosis + first tutor message
  POST   /api/sessions/{id}/messages         student reply (text and/or photo) -> tutor reply
  POST   /api/sessions/{id}/language         switch reply language
  DELETE /api/sessions/{id}                  forget the session (and its photos)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .config import settings
from .images import ImageRejected, process_upload
from .llm import LLMError
from .schemas import ConfirmRequest, LanguageRequest
from .store import limiter, store
from .tutor import (
    change_language,
    confirm_and_diagnose,
    handle_student_message,
    public_diagnosis,
    public_read,
    public_state,
    read_photos,
)
from .verifier import run_check

logging.basicConfig(level=os.environ.get("SEEKHO_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("seekho")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
TRUST_PROXY = os.environ.get("SEEKHO_TRUST_PROXY") == "1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start the SymPy fork server now so the first student does not wait for it.
    await run_in_threadpool(run_check, "compare_answers", {"student_answer": [], "reference_answer": []}, 20)
    log.info("ready: backend=%s model=%s chat_model=%s llm_configured=%s", settings.llm_backend, settings.model, settings.chat_model, settings.llm_configured)
    yield


app = FastAPI(title="Seekho Maths Tutor", lifespan=lifespan, docs_url=None, redoc_url=None)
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


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = CSP
    if request.url.path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


@app.exception_handler(LLMError)
async def _llm_error(_: Request, exc: LLMError):
    log.warning("LLMError %s: %s", exc.status, exc)
    return _error(exc.status, exc.user_message)


@app.exception_handler(ImageRejected)
async def _image_error(_: Request, exc: ImageRejected):
    return _error(400, str(exc))


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    return _error(422, "Some of the information sent was missing or too long. Please check and try again.")


@app.exception_handler(Exception)
async def _unexpected(_: Request, exc: Exception):
    log.exception("unexpected error")
    return _error(500, "Something went wrong on our side. Please try again.")


def _client_key(request: Request) -> str:
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit(request: Request, cost: int = 1) -> Optional[JSONResponse]:
    if not limiter.allow(_client_key(request), cost):
        return _error(429, "You're going a bit fast. Please wait a few minutes before trying again.")
    return None


def _require_llm() -> Optional[JSONResponse]:
    if not settings.llm_configured:
        return _error(
            503,
            "This server has no AI key configured. Set ANTHROPIC_API_KEY in the environment and restart (see README).",
        )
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
        return None, _error(404, "This session has expired. Please upload your photo again.")
    return s, None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "llm_configured": settings.llm_configured,
        "backend": settings.llm_backend,
        "model": settings.model,
        "sessions": len(store),
    }


@app.post("/api/sessions")
async def create_session(
    request: Request,
    images: List[UploadFile] = File(...),
    language: str = Form("english"),
):
    if (err := _require_llm()) or (err := _rate_limit(request)):
        return err
    if not images:
        return _error(400, "Please choose at least one photo.")
    if len(images) > settings.max_images:
        return _error(400, f"Please upload at most {settings.max_images} photos (question + working).")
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
        result = await run_in_threadpool(read_photos, session)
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


@app.get("/api/sessions/{sid}/images/{index}")
async def get_image(sid: str, index: int):
    s, err = _get_session(sid)
    if err:
        return err
    if not 0 <= index < len(s.images):
        return _error(404, "No such image.")
    return Response(s.images[index].jpeg_bytes, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/sessions/{sid}/confirm")
async def confirm(sid: str, body: ConfirmRequest, request: Request):
    if (err := _require_llm()) or (err := _rate_limit(request, cost=2)):
        return err
    s, err = _get_session(sid)
    if err:
        return err
    if not s.lock.acquire(blocking=False):
        return _error(409, "Still working on your last request. Please wait a moment.")
    try:
        return await run_in_threadpool(confirm_and_diagnose, s, body)
    finally:
        s.lock.release()


@app.post("/api/sessions/{sid}/messages")
async def message(
    sid: str,
    request: Request,
    text: str = Form(""),
    image: Optional[UploadFile] = File(None),
):
    if (err := _require_llm()) or (err := _rate_limit(request)):
        return err
    s, err = _get_session(sid)
    if err:
        return err
    text = (text or "").strip()
    if len(text) > settings.max_message_chars:
        return _error(400, f"That message is too long. Please keep it under {settings.max_message_chars} characters.")
    img = None
    if image is not None and image.filename:
        img = await run_in_threadpool(process_upload, await _read_upload(image), settings.image_long_side)
    if not text and img is None:
        return _error(400, "Type a reply or attach a photo of your new working.")
    if not s.lock.acquire(blocking=False):
        return _error(409, "Still working on your last message. Please wait a moment.")
    try:
        return await run_in_threadpool(handle_student_message, s, text, img)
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

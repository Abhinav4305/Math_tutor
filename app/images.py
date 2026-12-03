"""Image intake: validate, decode, orient, downscale, re-encode.

Phone photos arrive as 3-12 MB JPEG/HEIC files, often rotated via EXIF. The
model needs an upright, reasonably sized JPEG, and the browser needs the
exact same pixels so that line positions (y_top / y_bottom) line up with the
picture the student sees.

Stress-test fixes (memory amplification: ~1 MB of PNG became +358 MB RAM):
  * The pixel count is checked from the header BEFORE decoding.
    (Pillow's own bomb guard only errors at 2x its limit.)
  * JPEGs are decoded in "draft" mode straight at reduced size.
  * At most N images decode at once, so a burst cannot multiply the peak.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

from .config import settings

try:  # HEIC/HEIF support (iPhones). Optional: without it HEIC uploads get a clear error.
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except Exception:  # pragma: no cover - depends on platform wheels
    HEIC_SUPPORTED = False

Image.MAX_IMAGE_PIXELS = settings.max_megapixels * 1_000_000  # also guards formats we do not pre-check

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "HEIC", "MPO"}
_DECODE_SLOTS = threading.BoundedSemaphore(4)


class ImageRejected(ValueError):
    """Raised with a student-friendly message when an upload cannot be used."""


@dataclass
class ProcessedImage:
    jpeg_bytes: bytes
    width: int
    height: int


def process_upload(raw: bytes, long_side: int) -> ProcessedImage:
    if not raw:
        raise ImageRejected("The file is empty. Please choose a photo of your work.")
    if not _DECODE_SLOTS.acquire(timeout=30):
        raise ImageRejected("The server is busy reading other photos. Please try again in a moment.")
    try:
        return _process(raw, long_side)
    finally:
        _DECODE_SLOTS.release()


def _process(raw: bytes, long_side: int) -> ProcessedImage:
    try:
        img = Image.open(io.BytesIO(raw))
        fmt = (img.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise ImageRejected(
                f"Unsupported file type ({fmt or 'unknown'}). Please upload a JPG, PNG, WEBP or HEIC photo."
            )
        w0, h0 = img.size
        if w0 * h0 > settings.max_megapixels * 1_000_000:
            raise ImageRejected("That image is far too large. Please upload a normal phone photo.")
        if fmt in ("JPEG", "MPO"):
            img.draft("RGB", (long_side, long_side))  # decode at 1/2, 1/4 or 1/8 scale where possible
        img.load()
    except ImageRejected:
        raise
    except Image.DecompressionBombError:
        raise ImageRejected("That image is far too large. Please upload a normal phone photo.")
    except UnidentifiedImageError:
        hint = "" if HEIC_SUPPORTED else " (HEIC photos are not supported on this server; set your camera to JPG)"
        raise ImageRejected("We couldn't open that file as an image" + hint + ".")
    except Exception:
        raise ImageRejected("We couldn't read that image. It may be damaged; please take the photo again.")

    try:
        img.seek(0)  # animated / multi-frame files: first frame only
    except Exception:
        pass

    img = ImageOps.exif_transpose(img)  # "sideways" phone photos become upright

    if img.mode not in ("RGB", "L"):
        background = Image.new("RGB", img.size, (255, 255, 255))  # flatten transparency onto white
        rgba = img.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        img = background
    img = img.convert("RGB")

    w, h = img.size
    if min(w, h) < 200:
        raise ImageRejected("The photo is too small to read. Please take a closer, clearer photo.")
    if max(w, h) / max(1, min(w, h)) > 8:
        raise ImageRejected("That image has a very unusual shape. Please photograph the page normally.")

    scale = long_side / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    stat = ImageStat.Stat(img.convert("L"))  # blank page, lens cap, all-black
    if stat.stddev[0] < 4:
        raise ImageRejected("The photo looks blank. Please make sure your working is visible and well lit.")

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88, optimize=True)
    result = ProcessedImage(jpeg_bytes=out.getvalue(), width=img.size[0], height=img.size[1])
    img.close()
    return result

"""Image intake: validate, decode, orient, downscale, re-encode.

Phone photos arrive as 3-12 MB JPEG/HEIC files, often rotated via EXIF. The
model needs an upright, reasonably sized JPEG, and the browser needs the
exact same pixels so that line positions (y_top / y_bottom) line up with the
picture the student sees.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

try:  # HEIC/HEIF support (iPhones). Optional: without it HEIC uploads get a clear error.
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIC_SUPPORTED = True
except Exception:  # pragma: no cover - depends on platform wheels
    HEIC_SUPPORTED = False

# Refuse decompression bombs (a tiny file that expands to gigapixels).
# 40 MP covers every current phone camera.
Image.MAX_IMAGE_PIXELS = 40_000_000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "HEIC", "MPO"}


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

    try:
        img = Image.open(io.BytesIO(raw))
        fmt = (img.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise ImageRejected(
                f"Unsupported file type ({fmt or 'unknown'}). Please upload a JPG, PNG, WEBP or HEIC photo."
            )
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

    # Animated/multi-frame files: use the first frame only.
    try:
        img.seek(0)
    except Exception:
        pass

    # Apply EXIF orientation so "sideways" phone photos become upright.
    img = ImageOps.exif_transpose(img)

    if img.mode not in ("RGB", "L"):
        # Flatten transparency onto white (screenshots / PNG exports).
        background = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        img = background
    img = img.convert("RGB")

    w, h = img.size
    if min(w, h) < 200:
        raise ImageRejected("The photo is too small to read. Please take a closer, clearer photo.")
    if max(w, h) / max(1, min(w, h)) > 8:
        raise ImageRejected("That image has a very unusual shape. Please photograph the page normally.")

    # Near-uniform image (blank page, lens cap, all-black) -> nothing to read.
    stat = ImageStat.Stat(img.convert("L"))
    if stat.stddev[0] < 4:
        raise ImageRejected("The photo looks blank. Please make sure your working is visible and well lit.")

    scale = long_side / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=88, optimize=True)
    return ProcessedImage(jpeg_bytes=out.getvalue(), width=img.size[0], height=img.size[1])

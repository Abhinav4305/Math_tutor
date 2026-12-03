import io

import pytest
from PIL import Image

from app.images import ImageRejected, process_upload


def png(w=800, h=600, color=(255, 255, 255), mode="RGB", noise=True):
    img = Image.new(mode, (w, h), color if mode == "RGB" else (255, 255, 255, 0))
    if noise:
        img.paste((0, 0, 0) if mode == "RGB" else (0, 0, 0, 255), (50, 50, 300, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_normal_image_downscaled_to_jpeg():
    out = process_upload(png(4000, 3000), 1568)
    assert max(out.width, out.height) == 1568
    assert out.jpeg_bytes[:2] == b"\xff\xd8"


def test_transparent_png_flattened():
    out = process_upload(png(mode="RGBA"), 1568)
    assert out.width == 800


@pytest.mark.parametrize("raw,msg", [
    (b"", "empty"),
    (b"not an image at all", "couldn't open"),
    (b"%PDF-1.4 fake", "couldn't open"),
])
def test_rejects_non_images(raw, msg):
    with pytest.raises(ImageRejected) as e:
        process_upload(raw, 1568)
    assert msg in str(e.value).lower()


def test_rejects_blank():
    with pytest.raises(ImageRejected, match="blank"):
        process_upload(png(noise=False), 1568)


def test_rejects_tiny():
    with pytest.raises(ImageRejected, match="too small"):
        process_upload(png(100, 100), 1568)


def test_rejects_decompression_bomb():
    img = Image.new("L", (12000, 12000), 255)  # 144 MP, compresses to almost nothing
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(ImageRejected):
        process_upload(buf.getvalue(), 1568)


def test_exif_rotation_applied():
    img = Image.new("RGB", (800, 400), (255, 255, 255))
    img.paste((0, 0, 0), (10, 10, 200, 100))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = process_upload(buf.getvalue(), 1568)
    assert (out.width, out.height) == (400, 800)


def test_truncated_jpeg_rejected_gracefully():
    good = process_upload(png(), 1568).jpeg_bytes
    with pytest.raises(ImageRejected):
        process_upload(good[: len(good) // 3], 1568)

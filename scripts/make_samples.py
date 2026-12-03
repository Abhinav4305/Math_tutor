"""Generate sample "notebook photos" for testing and for reviewers without handwriting at hand.

These are synthetic: a handwriting-style font (Kalam, SIL Open Font License,
by the Indian Type Foundry) on ruled paper, with jitter, a slight page
rotation, uneven lighting and noise to imitate a phone photo. Real
handwriting is messier: record the demo with real photos too.

Usage:
    python scripts/make_samples.py --font /path/to/kalam-latin-400-normal.woff

The Kalam font is published on npm as @fontsource/kalam and on Google Fonts.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1200, 1500
MARGIN_X = 150
RULE_GAP = 72
TOP = 230

SAMPLES = [
    {
        "file": "quadratic_sign_error.jpg",
        "title": "Quadratic formula (Q3)",
        "question": "Q3. Solve x² − 5x + 6 = 0 using the quadratic formula.",
        "lines": [
            "a = 1, b = −5, c = 6",
            "D = b² − 4ac = 25 − 24 = 1",
            "x = (−b ± √[D]) / 2a",
            "x = (−5 ± 1) / 2",
            "x = −4/2 or x = −6/2",
            "x = −2 or x = −3",
        ],
    },
    {
        "file": "ap_nth_term.jpg",
        "title": "10th term of an AP (Q7)",
        "question": "Q7. Find the 10th term of the AP: 3, 7, 11, 15, ...",
        "lines": [
            "a = 3, d = 7 − 3 = 4",
            "aₙ = a + nd",
            "a₁₀ = 3 + 10 × 4",
            "= 3 + 40",
            "= 43",
        ],
    },
    {
        "file": "binomial_square.jpg",
        "title": "Solve (x + 3)² = x² + 15 (Q2)",
        "question": "Q2. Solve for x: (x + 3)² = x² + 15",
        "lines": [
            "(x + 3)² = x² + 15",
            "x² + 9 = x² + 15",
            "9 = 15",
            "so no solution",
        ],
    },
    {
        "file": "lost_root.jpg",
        "title": "Solve x² = 3x (Q5)",
        "question": "Q5. Solve: x² = 3x",
        "lines": [
            "x² = 3x",
            "x = 3   (dividing both sides by x)",
            "so, x = 3",
        ],
    },
    {
        "file": "correct_linear.jpg",
        "title": "Solve 2x + 3 = 11 (Q1)",
        "question": "Q1. Solve: 2x + 3 = 11",
        "lines": [
            "2x + 3 = 11",
            "2x = 11 − 3",
            "2x = 8",
            "x = 8/2 = 4",
        ],
    },
]

SUBSCRIPTS = str.maketrans("ₙ₁₀", "n10")


def draw_text_with_radicals(draw: ImageDraw.ImageDraw, xy, text: str, font, fill):
    """Draws text; '√[...]' is drawn as a hand-made radical sign (the font has no √ glyph)."""
    x, y = xy
    for part in re.split(r"(√\[[^\]]*\])", text):
        if not part:
            continue
        if part.startswith("√["):
            inner = part[2:-1]
            w = draw.textlength(inner, font=font)
            h = font.size
            # tick + long stroke + overline
            draw.line([(x, y + h * 0.55), (x + 8, y + h * 0.48), (x + 18, y + h * 0.95), (x + 30, y + h * 0.05), (x + 36 + w, y + h * 0.05)], fill=fill, width=3)
            draw.text((x + 34, y), inner, font=font, fill=fill)
            x += 40 + w
        else:
            # Subscripts: draw smaller and lower.
            for chunk in re.split(r"([ₙ₁₀]+)", part):
                if not chunk:
                    continue
                if re.fullmatch(r"[ₙ₁₀]+", chunk):
                    small = font.font_variant(size=int(font.size * 0.6))
                    plain = chunk.translate(SUBSCRIPTS)
                    draw.text((x, y + font.size * 0.45), plain, font=small, fill=fill)
                    x += draw.textlength(plain, font=small) + 2
                else:
                    draw.text((x, y), chunk, font=font, fill=fill)
                    x += draw.textlength(chunk, font=font)


def make_page(sample: dict, font_path: str, seed: int) -> Image.Image:
    rng = random.Random(seed)
    page = Image.new("RGB", (W, H), (250, 249, 244))
    d = ImageDraw.Draw(page)
    # ruled lines + margin
    for y in range(TOP - RULE_GAP, H - 60, RULE_GAP):
        d.line([(0, y), (W, y)], fill=(178, 200, 228), width=2)
    d.line([(MARGIN_X - 30, 0), (MARGIN_X - 30, H)], fill=(225, 120, 120), width=3)

    q_font = ImageFont.truetype(font_path, 44)
    ink_q = (30, 30, 40)
    d.text((MARGIN_X, TOP - RULE_GAP - 52), sample["question"], font=q_font, fill=ink_q)

    ink = (24, 44, 128)
    for i, line in enumerate(sample["lines"]):
        size = rng.randint(50, 56)
        f = ImageFont.truetype(font_path, size)
        y = TOP + i * RULE_GAP * 1.35 - size * 0.75 + rng.randint(-4, 4)
        x = MARGIN_X + rng.randint(0, 25)
        layer = Image.new("RGBA", (W, int(size * 2)), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        draw_text_with_radicals(ld, (0, int(size * 0.3)), line, f, ink + (255,))
        layer = layer.rotate(rng.uniform(-1.2, 1.2), resample=Image.BICUBIC, expand=False)
        page.paste(layer, (int(x), int(y - size * 0.3)), layer)

    # photo-like degradation: slight rotation, lighting gradient, noise, blur
    page = page.rotate(rng.uniform(-2.0, 2.0), resample=Image.BICUBIC, expand=True, fillcolor=(120, 110, 95))
    grad = Image.linear_gradient("L").resize(page.size).rotate(rng.choice([0, 90, 180, 270]))
    shade = Image.new("RGB", page.size, (60, 55, 45))
    page = Image.composite(shade, page, grad.point(lambda v: int(v * 0.18)))
    noise = Image.effect_noise(page.size, 18).convert("RGB")
    page = Image.blend(page, noise, 0.06)
    return page.filter(ImageFilter.GaussianBlur(0.6))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", required=True, help="Path to a handwriting font (e.g. Kalam .woff/.ttf)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "static" / "samples"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, s in enumerate(SAMPLES):
        img = make_page(s, args.font, seed=100 + i)
        img.save(out / s["file"], quality=85)
        thumb = img.copy()
        thumb.thumbnail((340, 340))
        thumb_name = s["file"].replace(".jpg", ".thumb.jpg")
        thumb.save(out / thumb_name, quality=80)  # small preview for the picker (slow networks)
        manifest.append({"file": s["file"], "thumb": thumb_name, "title": s["title"]})
        print("wrote", out / s["file"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

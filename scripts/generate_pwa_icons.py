#!/usr/bin/env python3
"""Generate Android/PWA launcher icons from the approved original VITANGI artwork."""
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "vitangi-cover.webp"
OUT = ROOT / "pwa-icons"
OUT.mkdir(exist_ok=True)

if not SOURCE.is_file():
    raise SystemExit("Missing approved VITANGI cover artwork: assets/vitangi-cover.webp")

source = Image.open(SOURCE).convert("RGB")
for dimension in (192, 512):
    canvas = Image.new("RGBA", (dimension, dimension), "#030604")
    image = source.copy()
    image.thumbnail((int(dimension * 0.94), int(dimension * 0.94)), Image.Resampling.LANCZOS)
    canvas.paste(image, ((dimension - image.width) // 2, (dimension - image.height) // 2))
    mask = Image.new("L", (dimension, dimension), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, dimension - 1, dimension - 1),
        radius=int(dimension * 0.19), fill=255
    )
    canvas.putalpha(mask)
    canvas.save(OUT / f"icon-{dimension}.png", optimize=True)

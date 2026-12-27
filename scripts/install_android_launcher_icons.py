#!/usr/bin/env python3
"""Install the approved VITANGI artwork into native Android launcher resources."""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ANDROID_RES = ROOT / "android" / "app" / "src" / "main" / "res"
SOURCE = ROOT / "pwa-icons" / "icon-512.png"

if not SOURCE.is_file():
    raise SystemExit("Missing generated VITANGI launcher icon: pwa-icons/icon-512.png")

sizes = {"mipmap-mdpi": 48, "mipmap-hdpi": 72, "mipmap-xhdpi": 96,
         "mipmap-xxhdpi": 144, "mipmap-xxxhdpi": 192}
source = Image.open(SOURCE).convert("RGBA")
for folder, size in sizes.items():
    target = ANDROID_RES / folder
    target.mkdir(parents=True, exist_ok=True)
    icon = source.resize((size, size), Image.Resampling.LANCZOS)
    for filename in ("ic_launcher.png", "ic_launcher_round.png",
                     "ic_launcher_foreground.png"):
        icon.save(target / filename, optimize=True)

adaptive = ANDROID_RES / "mipmap-anydpi-v26"
adaptive.mkdir(parents=True, exist_ok=True)
xml = """<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@android:color/black"/>
    <foreground android:drawable="@mipmap/ic_launcher_foreground"/>
</adaptive-icon>
"""
for filename in ("ic_launcher.xml", "ic_launcher_round.xml"):
    (adaptive / filename).write_text(xml, encoding="utf-8")

print("Installed approved VITANGI artwork as the native Android launcher icon.")

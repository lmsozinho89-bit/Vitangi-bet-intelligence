#!/usr/bin/env python3
"""Generate the raster PWA icons required by Chromium from VITANGI branding."""
from pathlib import Path
from PIL import Image, ImageDraw
import math

OUT = Path("pwa-icons")
OUT.mkdir(exist_ok=True)

def make_icon(size: int) -> Image.Image:
    image = Image.new("RGB", (size, size), "#070c09")
    draw = ImageDraw.Draw(image)
    px = lambda n: int(round(n * size))
    draw.ellipse((px(.07), px(.07), px(.93), px(.93)),
                 fill="#0d2517", outline="#e2c15d", width=max(2, px(.012)))
    draw.ellipse((px(.14), px(.14), px(.86), px(.86)),
                 outline="#4b8e45", width=max(2, px(.006)))
    crown = [(px(.29),px(.42)),(px(.25),px(.25)),(px(.40),px(.34)),
             (px(.50),px(.19)),(px(.60),px(.34)),(px(.75),px(.25)),
             (px(.71),px(.42))]
    draw.polygon(crown, fill="#a7ff4f", outline="#e2c15d")
    draw.rounded_rectangle((px(.29),px(.43),px(.71),px(.49)),
                           radius=px(.02), fill="#e2c15d")
    radius = px(.19)
    center_y = px(.55) + radius
    draw.ellipse((px(.5)-radius,px(.55),px(.5)+radius,px(.55)+2*radius),
                 fill="#f1f5ed", outline="#e2c15d", width=max(2,px(.006)))
    ball_r = px(.065)
    points = [(px(.5)+ball_r*math.cos(-math.pi/2+i*2*math.pi/5),
               center_y+ball_r*math.sin(-math.pi/2+i*2*math.pi/5))
              for i in range(5)]
    draw.polygon(points, fill="#070c09")
    return image

for dimension in (192, 512):
    make_icon(dimension).save(OUT / f"icon-{dimension}.png", optimize=True)

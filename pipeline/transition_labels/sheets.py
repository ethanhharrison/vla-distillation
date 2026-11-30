"""Losslessly align the four inputs for inspection; thumbnails are never model inputs."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .common import lines
from .data import SLOTS


def make(pack, out):
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for row in lines(pack / "samples.jsonl"):
        sheet = Image.new("RGB", (1000, 640), "#181d21")
        draw = ImageDraw.Draw(sheet)
        for i, k in enumerate(SLOTS):
            x = (i % 2) * 500
            y = (i // 2) * 320
            with Image.open(pack / row["images"][k]["path"]) as im:
                im = im.convert("RGB")
                im.thumbnail((496, 295))
                sheet.paste(im, (x + (500 - im.width) // 2, y + 23))
            draw.text(
                (x + 8, y + 6), k.replace("_", " ").upper(), font=font, fill="white"
            )
        sheet.save(out / (row["id"] + ".jpg"), quality=93)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    make(a.pack, a.out)

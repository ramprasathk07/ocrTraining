"""Printed English eval crops, rendered from held-out IAM *test* text (never trained on): a check
that Indic training does not hurt general English reading. Two crop sources, split `dev`:
- en_printed_lines: one IAM test line per image;
- en_printed_paras: 3-6 IAM test lines per image (neighbours in id order, not always one text),
  one printed line each: shows whether the model still reads past the first line.

    python -m dataEngine.sources.render_english
"""

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dataEngine.records import CropRecord, read_crops, write_jsonl
from dataEngine.storage import storage_path
from tracking import load_env

FONTS = ["arial", "times", "calibri", "cour", "georgia", "verdana", "tahoma", "segoeui"]


def render(lines: list[str], font: ImageFont.FreeTypeFont, pad: int) -> Image.Image:
    ascent, descent = font.getmetrics()
    step = int((ascent + descent) * 1.3)
    width = max(int(font.getlength(line)) for line in lines) + 2 * pad
    height = step * (len(lines) - 1) + ascent + descent + 2 * pad
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        draw.text((pad, pad + i * step), line, font=font, fill=0)
    return image


def write_source(name: str, texts: list[list[str]], out: Path, fonts: Path, seed: int) -> None:
    rng, folder, records = random.Random(seed), out / name, []
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for i, lines in enumerate(texts):
        font = ImageFont.truetype(str(fonts / f"{rng.choice(FONTS)}.ttf"), rng.randint(24, 40))
        image = f"images/{i:05d}.png"
        render(lines, font, rng.randint(12, 40)).save(folder / image)
        level = "line" if len(lines) == 1 else "region"
        records.append(
            CropRecord(
                f"{name}/dev/{i:05d}",
                image,
                "\n".join(lines),
                ("en",),
                "printed",
                level,
                name,
                "dev",
            )
        )
    write_jsonl(folder / "records.jsonl", records)
    manifest = {
        "source": {
            "name": name,
            "converter": "render_english",
            "text": "iam_lines test split",
            "fonts": FONTS,
            "seed": seed,
            "out_dir": folder.as_posix(),
        },
        "records": len(records),
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    assert all((folder / r.image).is_file() for r in records), f"{name}: missing images"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--iam", type=Path, default=Path("outputs/data/crops/iam_lines"))
    parser.add_argument("--out", type=Path, default=Path("outputs/data/crops"))
    # shortcut: Windows system fonts; on Linux point --fonts at a folder with the same .ttf names
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--count", type=int, default=100, help="images per source")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    load_env()
    args.iam = storage_path(args.iam)
    args.out = storage_path(args.out)

    text = [r.text for r in read_crops(args.iam) if r.split == "test"]
    rng = random.Random(args.seed)
    lines = [[text[i]] for i in rng.sample(range(len(text)), args.count)]
    paras = []
    for start in rng.sample(range(len(text) - 6), args.count):
        paras.append(text[start : start + rng.randint(3, 6)])
    write_source("en_printed_lines", lines, args.out, args.fonts, args.seed)
    write_source("en_printed_paras", paras, args.out, args.fonts, args.seed + 1)
    print(f"{args.count} lines + {args.count} paragraphs -> {args.out}/en_printed_*")


if __name__ == "__main__":
    main()

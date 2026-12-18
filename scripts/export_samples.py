"""Write a few samples per source exactly as training and evaluation read them, for a manual check.

    python -m scripts.export_samples --config configs/stage1/1a_printed.toml \
        --override configs/experiments/1a_nayana_pilot.toml --out outputs/verify_samples/stage1a

Training sources use the train split, eval sources the suite's split. Per sample: the model input
(unlabeled page areas masked), the full image with numbered label boxes (pages only) and the
target text. Open index.html to compare them side by side.
"""

import argparse
import html
import random
from pathlib import Path

from PIL import ImageDraw

from dataEngine.storage import read_config
from dataEngine.tasks import get_task, read_split
from models.deepseek_ocr.inputs import load_image


def export(raw: dict, out: Path, count: int) -> int:
    """Seeded by [train] seed, so the same config always exports the same samples."""
    groups = [("train", s) for s in raw["data"]["sources"]]
    if "eval" in raw:
        groups += [(raw["eval"].get("split", "dev"), s) for s in raw["eval"]["sources"]]
    page = [f"<h1>{html.escape(raw['name'])}</h1>"]
    written = 0
    for split, source in groups:
        task, path = get_task(source["task"]), Path(source["path"])
        splits = Path(source["splits"]) if source.get("splits") else None
        records = read_split(task, path, split, splits)
        if not records:
            raise ValueError(f"{source['name']}: no {split} records at {path}")
        folder = out / split / source["name"]
        folder.mkdir(parents=True, exist_ok=True)
        page.append(f"<h2>{split} / {html.escape(source['name'])} ({len(records)} records)</h2>")
        rng = random.Random(raw["train"]["seed"])
        for i, record in enumerate(rng.sample(records, min(count, len(records)))):
            sample = task(record, path)
            load_image(sample.image, sample.text_boxes).save(folder / f"{i}_input.png")
            (folder / f"{i}_target.txt").write_text(sample.target, encoding="utf-8")
            cells = [f"{split}/{source['name']}/{i}_input.png"]
            if sample.text_boxes:
                image = load_image(sample.image)
                draw = ImageDraw.Draw(image)
                for n, box in enumerate(sample.text_boxes, 1):
                    draw.rectangle(box, outline="red", width=4)
                    draw.text((box[0] + 6, box[1] + 4), str(n), fill="red", font_size=48)
                image.save(folder / f"{i}_boxes.jpg", quality=85)
                cells.append(f"{split}/{source['name']}/{i}_boxes.jpg")
            images = "".join(
                f'<img src="{c}" style="max-width:45%;border:1px solid #888">' for c in cells
            )
            target = html.escape(sample.target)
            page.append(
                f"<p><b>{html.escape(str(getattr(record, 'id', '')))}</b></p>{images}"
                f"<pre style='white-space:pre-wrap;font-size:16px'>{target}</pre><hr>"
            )
            written += 1
    (out / "index.html").write_text("\n".join(page), encoding="utf-8")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--override", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    written = export(read_config(args.config, args.override), args.out, args.count)
    print(f"{written} samples -> {args.out / 'index.html'}")


if __name__ == "__main__":
    main()

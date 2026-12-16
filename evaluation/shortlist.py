"""Build fixed test cohorts and run one isolated GPU scoring job."""

import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from dataEngine.storage import logical_path, storage_path
from dataEngine.storage import read_config as config

PUBLIC = Path("configs/eval/hi_en_categories.toml")
GOLDEN = Path("configs/data/test_data.toml")
TRAIN = Path("configs/data/training_data.toml")
CATEGORIES = ("hi_handwritten", "hi_printed", "en_handwritten", "en_printed")


def prepare(suite, workers):
    def cli(path, *args):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dataEngine",
                "--config",
                str(path),
                "--workers",
                str(workers),
                *args,
            ],
            check=True,
        )

    if suite == "golden":
        cli(GOLDEN, "golden")
        splits = Path(config(GOLDEN)["split"]["out_dir"])
        if not (splits / "test.txt").exists():
            cli(GOLDEN, "split")
        cli(GOLDEN, "crops", "--source", "golden_regions")
        return
    for source in config(PUBLIC)["eval"]["sources"]:
        name = source["name"]
        downloads = ["icdar24_hw", "icdar24_hw_words"] if name == "icdar24_hw_lines" else [name]
        for download in downloads:
            cli(TRAIN, "download", "--source", download)
        cli(TRAIN, "crops", "--source", name)


def balanced(items, size):
    """Round-robin over the runner's seeded per-source shuffles, one record per file."""
    groups = defaultdict(list)
    for item in items:
        groups[item["source"]].append(item)
    sample, seen = [], set()
    for batch in zip_longest(*groups.values()):
        for item in batch:
            if item and item["image"] not in seen:
                sample.append(item)
                seen.add(item["image"])
                if len(sample) == size:
                    return sample
    raise ValueError(f"Only {len(sample)} distinct test files available, expected {size}")


def printed_english(lines, size, seed):
    """Use distinct IAM test transcripts outside the handwriting sample."""
    from PIL import ImageFont

    from dataEngine.sources.render_english import render

    fonts = []
    for filename in (
        "DejaVuSans.ttf",
        "DejaVuSerif.ttf",
        "DejaVuSansMono.ttf",
        "LiberationSans-Regular.ttf",
        "LiberationSerif-Regular.ttf",
        "arial.ttf",
        "times.ttf",
        "cour.ttf",
    ):
        try:
            fonts.append(ImageFont.truetype(filename, 32))
        except OSError:
            continue
    if not fonts:
        fonts = [ImageFont.load_default(size=32)]
    rng = random.Random(seed)
    folder = storage_path("outputs/eval/hi_en_printed_test")
    folder.mkdir(parents=True, exist_ok=True)
    generated = []
    seen = set()
    for line in lines:
        text = line["target"]
        if not text.strip() or text in seen:
            continue
        seen.add(text)
        font = rng.choice(fonts).font_variant(size=rng.randint(24, 40))
        image = render([text], font, rng.randint(12, 40))
        path = folder / f"{hashlib.sha256(image.tobytes()).hexdigest()}.png"
        image.save(path)
        generated.append(
            line
            | dict(
                id="en_printed_lines/" + line["id"],
                script="printed",
                source="en_printed_lines",
                image=str(path),
            )
        )
        if len(generated) == size:
            return generated
    raise ValueError(f"Insufficient separate IAM test text for {size} printed English lines")


def sample_categories(items, size, seed):
    groups = defaultdict(list)
    for item in items:
        (lang,) = item["langs"]
        groups[f"{lang}_{item['script']}"].append(item)
    selected = []
    for category in CATEGORIES[:-1]:
        selected.extend(balanced(groups[category], size))
    used = {item["target"] for item in selected if item["source"] == "iam_lines"}
    remaining = (i for i in items if i["source"] == "iam_lines" and i["target"] not in used)
    selected.extend(printed_english(remaining, size, seed))
    if len({i["image"] for i in selected}) != size * len(CATEGORIES):
        raise ValueError("Duplicate image paths across categories")
    return selected


def cohort(suite, size):
    from evaluation.__main__ import select_items

    raw = config(PUBLIC)
    if suite == "golden":
        source = next(s for s in config(GOLDEN)["sources"] if s["name"] == "golden_regions")
        raw["image"] = dict(base_size=1024, image_size=1024, crop_mode=False)
        raw["eval"]["sources"] = [
            dict(
                name="golden_regions",
                task="crop_ocr",
                path=source["out_dir"],
                limit=sys.maxsize,
                max_new_tokens=1536,
            )
        ]
    else:
        for source in raw["eval"]["sources"]:
            source["limit"] = sys.maxsize if source["name"] == "iam_lines" else size
    items, skipped = select_items(raw, "test")
    missing = {s["name"] for s in raw["eval"]["sources"]} - {i["source"] for i in items}
    if skipped or missing:
        raise ValueError(f"Missing or empty test sources: {sorted(missing)}")
    extra = {}
    if suite != "golden":
        items = sample_categories(items, size, raw["eval"]["seed"])
        counts = Counter(f"{i['langs'][0]}_{i['script']}" for i in items)
        if counts != dict.fromkeys(CATEGORIES, size):
            raise ValueError(f"Unexpected category counts: {counts}")
        extra = dict(categories=dict(counts), synthetic_sources=["en_printed_lines"])
    digest = hashlib.sha256()
    for item in items:
        # Match the platform's original str(Path) even after relocating the dataset.
        portable = item | {"image": str(Path(logical_path(item["image"])))}
        digest.update(json.dumps(portable, sort_keys=True).encode())
        digest.update(Path(item["image"]).read_bytes())
    return items, dict(
        n=len(items),
        seed=raw["eval"]["seed"],
        split="test",
        sources=dict(Counter(i["source"] for i in items)),
        digest=digest.hexdigest(),
        **extra,
    )


def worker(job):
    from accelerate import PartialState

    from evaluation.__main__ import run_checkpoint

    items = json.loads(Path(job["items"]).read_text("utf8"))
    state = PartialState()
    predictions = run_checkpoint(job["checkpoint"], items, job["raw"], "test", state)
    if state.is_main_process and len(predictions) != len(items):
        raise RuntimeError("Incomplete predictions")


if __name__ == "__main__":
    worker(json.loads(Path(sys.argv[1]).read_text("utf8")))

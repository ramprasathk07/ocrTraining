"""Build fixed test cohorts and run one isolated GPU scoring job."""

import hashlib
import json
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

PUBLIC = Path("configs/stage1/1m_multilingual.toml")
GOLDEN = Path("configs/data/test_data.toml")
TRAIN = Path("configs/data/training_data.toml")


def config(path):
    return tomllib.loads(path.read_text("utf8"))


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
            source["limit"] = size
    items, skipped = select_items(raw, "test")
    missing = {s["name"] for s in raw["eval"]["sources"]} - {i["source"] for i in items}
    if skipped or missing:
        raise ValueError(f"Missing or empty test sources: {sorted(missing)}")
    if suite != "golden":
        items = balanced(items, size)
    digest = hashlib.sha256()
    for item in items:
        digest.update(json.dumps(item, sort_keys=True).encode())
        digest.update(Path(item["image"]).read_bytes())
    return items, dict(
        n=len(items),
        seed=raw["eval"]["seed"],
        split="test",
        sources=dict(Counter(i["source"] for i in items)),
        digest=digest.hexdigest(),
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

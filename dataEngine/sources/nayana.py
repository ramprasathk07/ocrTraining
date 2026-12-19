"""NayanaOCR 2025 pages (Hindi or English) for free OCR. Keep only unambiguous vertical layouts."""

import hashlib
import io
import json
import re
import warnings
from collections import Counter
from pathlib import Path

from PIL import Image

from dataEngine.records import CropRecord, write_jsonl
from dataEngine.text import normalize_text

# Per language folder: region text field, a character the page must contain, and whether the
# field's line breaks are the image's. Hindi pages are re-typeset translations whose breaks come
# from the English source, so a Hindi region becomes one line (decided 2026-12-18).
LANGS = {
    "hi": ("translated_text", r"[\u0900-\u097f]", False),
    "en": ("english_text", r"[A-Za-z]", True),
}


def document_split(page_id, dev_percent):
    match = re.fullmatch(r"(document_\d+)_page_\d+", page_id)
    if not match or not 0 < dev_percent < 100:
        raise ValueError("Invalid document ID or split")
    bucket = int(hashlib.sha256(match[1].encode()).hexdigest(), 16) % 100
    return "dev" if bucket < dev_percent else "train"


def faint(data, boxes):
    """True if a labeled box has no pixel darker than 245: text too faint to learn from."""
    with Image.open(io.BytesIO(data)) as image:
        gray = image.convert("L")
        return any(gray.crop(box).getextrema()[0] >= 245 for box in boxes)


def oversized(data):
    """True past PIL's decompression-bomb limit: pages are ~8 MP, so >89 MP ones are unreadable
    at the model's 1024 view, slow to decode, and past 179 MP PIL refuses to open them."""
    try:
        with warnings.catch_warnings(action="error", category=Image.DecompressionBombWarning):
            Image.open(io.BytesIO(data)).close()
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        return True
    return False


def text_boxes(regions):
    """Only localized regions have labels. Outside text must not enter free OCR."""
    return tuple(
        (box["xmin"], box["ymin"], box["xmax"], box["ymax"])
        for box in sorted((r["bbox"] for r in regions), key=lambda b: b["ymin"])
    )


def transcript(regions, width, height, lang):
    # IDs are join keys, not reading order. Never train on partial transcripts.
    if not regions:
        raise ValueError("empty")
    field, script, keep_lines = LANGS[lang]
    lines = []
    bottom = 0
    for region in sorted(regions, key=lambda r: r["bbox"]["ymin"]):
        box = region["bbox"]
        if not (
            0 <= box["xmin"] < box["xmax"] <= width and 0 <= box["ymin"] < box["ymax"] <= height
        ):
            raise ValueError("invalid box")
        if box["ymin"] < bottom:
            raise ValueError("ambiguous order")
        bottom = box["ymax"]
        text = (region.get(field) or "").strip()
        if not text or "\ufffd" in text:
            raise ValueError("missing or invalid target")
        lines.append(normalize_text(text if keep_lines else " ".join(text.split())))
    result = "\n".join(lines)
    if not re.search(script, result):
        raise ValueError(f"no {lang} script")
    return result


def convert(source: dict, out_dir: Path, workers: int) -> int:
    import pyarrow.parquet as pq

    root = Path(source["root"])
    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    skipped = Counter()
    seen_ids = set()
    seen_images = set()
    records = []
    for index in range(source["shards"]):
        (file,) = root.glob(f"train-{index:05d}-of-*.parquet")
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(
            batch_size=8, columns=["image_id.txt", "jpg", "regions.json"]
        ):
            for row in batch.to_pylist():
                key = row["image_id.txt"]
                split = document_split(key, source["dev_percent"])
                if key in seen_ids:
                    raise ValueError(f"Repeated page ID: {key}")
                seen_ids.add(key)
                data = row["jpg"]["bytes"]
                checksum = hashlib.sha256(data).digest()
                if checksum in seen_images:
                    skipped["duplicate image"] += 1
                    continue
                seen_images.add(checksum)
                if oversized(data):
                    skipped["oversized page"] += 1
                    continue
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
                    try:
                        text = transcript(row["regions.json"], *image.size, source["lang"])
                    except ValueError as error:
                        skipped[str(error)] += 1
                        continue
                if faint(data, text_boxes(row["regions.json"])):
                    skipped["faint labeled region"] += 1
                    continue
                path = images / f"{key}.jpg"
                path.write_bytes(data)
                counts[split] += 1
                records.append(
                    CropRecord(
                        id=f"{source['name']}/{key}",
                        image=path.relative_to(out_dir).as_posix(),
                        text=text,
                        text_boxes=text_boxes(row["regions.json"]),
                        langs=(source["lang"],),
                        script="printed",
                        level="page",
                        source=source["name"],
                        split=split,
                    )
                )
    # The split is a pure function of the document ID, so it is the same in every language.
    split_rule = dict(
        method="sha256(document_id) % 100 < dev_percent", dev_percent=source["dev_percent"]
    )
    summary = dict(total=len(seen_ids), kept=counts, skipped=skipped, split=split_rule)
    (out_dir / "quality.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    if not counts["train"] or not counts["dev"]:
        raise ValueError(f"Insufficient page splits: {summary}")
    return write_jsonl(out_dir / "records.jsonl", records)

"""Read-only Stage 1A Nayana checks after conversion, including the masked model input."""

import argparse
import hashlib
import io
from collections import Counter
from pathlib import Path

from PIL import Image

from dataEngine.records import read_crops
from dataEngine.sources.nayana import document_split, faint, oversized, text_boxes, transcript
from dataEngine.storage import read_config
from models.deepseek_ocr.inputs import load_image
from tracking.lineage import sha256


def check(cfg):
    import pyarrow.parquet as pq

    (source,) = cfg["sources"]
    (download,) = cfg["downloads"]
    folder = Path(source["out_dir"])
    records = read_crops(folder)
    remaining = {r.id: r for r in records}
    if source["converter"] != "nayana" or not records or len(remaining) != len(records):
        raise ValueError("Expected unique Nayana records")
    counts = Counter()
    images = set()
    inputs = {}
    seen = set()
    issues = []
    if source["shards"] != len(download["archives"]):
        raise ValueError("Shard count mismatch")
    for n, entry in enumerate(download["archives"]):
        file = Path(source["root"]) / Path(entry["url"]).name
        if not file.name.startswith(f"train-{n:05d}-of-") or sha256(file) != entry["sha256"]:
            raise ValueError(f"Wrong file or checksum for {file}")
        for batch in pq.ParquetFile(file).iter_batches(
            batch_size=8, columns=["jpg", "image_id.txt", "regions.json"]
        ):
            for row in batch.to_pylist():
                key = row["image_id.txt"]
                uid = f"{source['name']}/{key}"
                if uid in seen:
                    raise ValueError(f"Duplicate page {uid}")
                seen.add(uid)
                data = row["jpg"]["bytes"]
                image_hash = hashlib.sha256(data).digest()
                if image_hash in images:
                    counts["duplicate_image"] += 1
                    continue
                images.add(image_hash)
                if oversized(data):
                    counts["filtered_oversized"] += 1
                    continue
                regions = row["regions.json"]
                with Image.open(io.BytesIO(data)) as raw:
                    try:
                        target = transcript(regions, *raw.size, source["lang"])
                    except ValueError:
                        counts["filtered_layout_or_text"] += 1
                        continue
                if faint(data, text_boxes(regions)):
                    counts["filtered_faint"] += 1
                    continue
                record = remaining.pop(uid, None)
                if (
                    record is None
                    or record.text != target
                    or record.text_boxes != text_boxes(regions)
                    or record.split != document_split(key, source["dev_percent"])
                    or record.level != "page"
                    or record.langs != (source["lang"],)
                    or record.script != "printed"
                    or record.source != source["name"]
                ):
                    raise ValueError(f"Incorrect or missing converted record {uid}")
                path = folder / record.image
                if sha256(path) != image_hash.hex():
                    raise ValueError(f"Wrong image for {uid}")
                image = load_image(path, record.text_boxes)
                digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).digest()
                if digest in inputs and inputs[digest] != record.split:
                    issues.append(f"Identical masked input across splits at {uid}")
                inputs[digest] = record.split
                for box in record.text_boxes:
                    if image.crop(box).convert("L").getextrema()[0] >= 245:
                        issues.append(f"Nearly blank labeled region at {uid} {box}")
                counts[record.split] += 1
        print(f"Checked {n + 1}/{source['shards']} shards", dict(counts), flush=True)
    if remaining or not counts["dev"] or not counts["train"]:
        raise ValueError(f"Unexpected records ({len(remaining)}) or empty split")
    if issues:
        raise ValueError(f"{len(issues)} issues: {issues[:20]}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    check(read_config(parser.parse_args().config))

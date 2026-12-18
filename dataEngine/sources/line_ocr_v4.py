"""Hindi-English Line OCR v4 (hari31416): printed lines from public-domain Hindi and English books
(1882-1950, visually verified) and synthetic renders. Non-commercial academic research terms.

Parquet columns used: image {bytes}, reference, data_source (real | synthetic), category,
crop_type. One source per `data_source` (set in config), so recipes weight real scans and
synthetic renders separately. Splits are the release's book-level ones; `blank_speck` crops
carry no text and are dropped.
"""

import io
from pathlib import Path

from PIL import Image

from dataEngine.records import CropRecord, relative_path, write_jsonl
from dataEngine.sources.labelled_folder import report_problems
from dataEngine.text import normalize_text

SPLITS = {"train": "train-*.parquet", "dev": "validation-*.parquet", "test": "test-*.parquet"}
LANGS = {
    "hindi": ("hi",),
    "english": ("en",),
    "mixed_hindi_english": ("hi", "en"),
    "numeric_or_format": (),
    "nonlinguistic": (),
}
COLUMNS = ["id", "image", "reference", "data_source", "category", "crop_type"]


def convert(source: dict, out_dir: Path, workers: int) -> int:
    import pyarrow.parquet as pq

    images = out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    records, problems = [], []
    for split, pattern in SPLITS.items():
        files = sorted(Path(source["root"]).glob(pattern))
        if not files:
            raise FileNotFoundError(f"{source['name']}: no {pattern} in {source['root']}")
        for file in files:
            for row in pq.read_table(file, columns=COLUMNS).to_pylist():
                if row["data_source"] != source["data_source"] or row["crop_type"] == "blank_speck":
                    continue
                text = normalize_text((row["reference"] or "").strip())
                data = row["image"]["bytes"]
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        image.verify()
                        suffix = image.format.lower()
                except (OSError, SyntaxError) as error:
                    problems.append({"id": row["id"], "problem": f"bad image: {error}"})
                    continue
                if not text:
                    problems.append({"id": row["id"], "problem": "empty text"})
                    continue
                path = images / f"{row['id']}.{suffix}"
                path.write_bytes(data)
                records.append(
                    CropRecord(
                        id=f"{source['name']}/{row['id']}",
                        image=relative_path(path, out_dir),
                        text=text,
                        langs=LANGS[row["category"]],
                        script="printed",
                        level="word" if row["crop_type"] == "synthetic_word" else "line",
                        source=source["name"],
                        split=split,
                    )
                )
    report_problems(problems, out_dir, source)
    return write_jsonl(out_dir / "records.jsonl", records)

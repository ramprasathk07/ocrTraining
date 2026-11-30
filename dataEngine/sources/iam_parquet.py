"""IAM handwritten English lines from Teklia's Parquet re-upload of the FKI release.

huggingface.co/datasets/Teklia/IAM-line (approved exception to the official-only rule, 2026-11-30):
one file per split with columns `image` ({bytes, path}: grayscale JPEG, 128 px high) and `text`.
The text is IAM's tokenized form ("chosen , and part . The"): the space before . , ; : ? ! ) and
after ( is removed, so targets read like the handwriting. Quotes stay as given, because one line
cannot tell whether a quote opens or closes. Set `files` (split -> parquet path) in the config.
"""

import io
import re
from pathlib import Path

from PIL import Image

from dataEngine.records import CropRecord, relative_path, write_jsonl
from dataEngine.sources.labelled_folder import report_problems
from dataEngine.text import normalize_text

SPACE_BEFORE = re.compile(r" ([.,;:?!)])")
SPACE_AFTER = re.compile(r"\( ")


def detokenize(text: str) -> str:
    """`part . The (a , b )` -> `part. The (a, b)`."""
    return SPACE_AFTER.sub("(", SPACE_BEFORE.sub(r"\1", text))


def _image_format(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
        return image.format.lower()


def convert(source: dict, out_dir: Path, workers: int) -> int:
    import pyarrow.parquet as pq  # only this converter needs it (installed with mlflow)

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    records, problems = [], []
    for split, path in source["files"].items():
        table = pq.read_table(path, columns=["image", "text"])
        rows = zip(table.column("image").to_pylist(), table.column("text").to_pylist(), strict=True)
        for number, (image, text) in enumerate(rows, start=1):
            text = normalize_text(detokenize(text or "").strip())
            try:
                image_format = _image_format(image["bytes"])
            except (OSError, SyntaxError) as error:
                problems.append({"split": split, "row": number, "problem": f"bad image: {error}"})
                continue
            if not text:
                problems.append({"split": split, "row": number, "problem": "empty text"})
                continue
            file = images_dir / f"{split}_{number:05d}.{image_format}"
            file.write_bytes(image["bytes"])
            records.append(
                CropRecord(
                    id=f"{source['name']}/{split}/{number:05d}",
                    image=relative_path(file, out_dir),
                    text=text,
                    langs=tuple(source["langs"]),
                    script=source["script"],
                    level=source["level"],
                    source=source["name"],
                    split=split,
                )
            )
    report_problems(problems, out_dir, source)
    return write_jsonl(out_dir / "records.jsonl", records)

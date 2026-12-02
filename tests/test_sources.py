import json
import tomllib
from pathlib import Path

import pytest
from conftest import GOLDEN, OVERRIDES, needs_golden
from PIL import Image

from dataEngine.golden import convert_document
from dataEngine.records import read_crops, write_jsonl
from dataEngine.sources import golden_regions, iam_parquet, icdar24, labelled_folder
from dataEngine.splits import assign_splits, write_splits
from dataEngine.tasks import FREE_OCR_PROMPT, crop_ocr
from dataEngine.text import normalize_text


def _toy_archive(root, missing_image=False):
    """train label file at the root; dev in its own folder with its own images (Mozhi layout)."""
    (root / "img").mkdir(parents=True)
    (root / "val" / "img").mkdir(parents=True)
    for i in range(2):
        if not (missing_image and i == 1):
            Image.new("RGB", (20, 10), "white").save(root / "img" / f"{i}.png")
    Image.new("RGB", (20, 10), "white").save(root / "val" / "img" / "2.png")
    (root / "train.txt").write_text("img/0.png\tनमस्ते\nimg/1.png\tपत्र\n", encoding="utf-8")
    (root / "val" / "val.txt").write_text("img/2.png\tक़\n", encoding="utf-8")
    return {
        "name": "toy",
        "root": str(root),
        "label_files": {"train": "train.txt", "dev": "val/val.txt"},
        "separator": "\t",
        "langs": ["hi"],
        "script": "handwritten",
        "level": "word",
    }


def test_labelled_folder_converts_every_split(repo_tmp):
    source = _toy_archive(repo_tmp / "raw")
    out = repo_tmp / "crops"
    assert labelled_folder.convert(source, out, workers=2) == 3
    records = read_crops(out)
    assert [(r.id, r.split) for r in records] == [
        ("toy/dev/0000001", "dev"),
        ("toy/train/0000001", "train"),
        ("toy/train/0000002", "train"),
    ]
    assert records[0].text == normalize_text("क़")
    assert (out / records[1].image).resolve() == (repo_tmp / "raw" / "img" / "0.png").resolve()
    dev_image = repo_tmp / "raw" / "val" / "img" / "2.png"
    assert (out / records[0].image).resolve() == dev_image.resolve()


def test_labelled_folder_fails_loudly_then_drops_only_when_allowed(repo_tmp):
    source = _toy_archive(repo_tmp / "raw", missing_image=True)
    out = repo_tmp / "crops"
    with pytest.raises(ValueError, match="1 invalid rows"):
        labelled_folder.convert(source, out, workers=1)
    assert labelled_folder.convert({**source, "drop_invalid": True}, out, workers=1) == 2
    problems = json.loads((out / "problems.json").read_text(encoding="utf-8"))
    assert problems[0]["line"] == 2 and problems[0]["split"] == "train"


@needs_golden
def test_golden_pages_to_crop_records(repo_tmp):
    documents = sorted(p for p in GOLDEN.iterdir() if (p / "manifest.json").is_file())
    pages, problems = [], []
    for document in documents:
        doc_pages, doc_problems = convert_document(document, GOLDEN, OVERRIDES)
        pages += doc_pages
        problems += doc_problems
    assert problems == []
    write_jsonl(repo_tmp / "pages.jsonl", pages)
    assignment, info = assign_splits(pages, 0.15, 0.15, 0.15, seed=1)
    write_splits(assignment, info, repo_tmp / "splits")

    source = {
        "name": "golden_regions",
        "pages": str(repo_tmp / "pages.jsonl"),
        "splits": str(repo_tmp / "splits"),
        "data_root": str(GOLDEN),
    }
    out = repo_tmp / "crops"
    assert golden_regions.convert(source, out, workers=1) == sum(len(p.blocks) for p in pages)
    records = read_crops(out)
    assert all((out / r.image).is_file() for r in records)
    sample = crop_ocr(records[0], out)
    assert sample.prompt == FREE_OCR_PROMPT
    assert sample.target == records[0].text


ICDAR_TEXTS = ["क", "ख", "ग", "घ", "ङ"]


def _icdar_archive(root):
    """Two pages of five words each; train.txt lists words in reverse, so order must come from n."""
    (root / "words" / "image").mkdir(parents=True)
    (root / "pages").mkdir()
    rows = []
    for page in ("101", "202"):
        for n, text in enumerate(ICDAR_TEXTS, start=1):
            word = root / "words" / "image" / f"{page}_{n}.jpg"
            Image.new("RGB", (10 + n, 8 + n), "white").save(word)
            rows.append(f"image/{page}_{n}.jpg\t{text}")
        Image.new("RGB", (40, 30), "white").save(root / "pages" / f"{page}.jpg")
        page_text = "  ".join(ICDAR_TEXTS) + "\n"  # extra spaces: collapsed in the target
        (root / "pages" / f"{page}.txt").write_text(page_text, encoding="utf-8")
    (root / "words" / "train.txt").write_text("\n".join(reversed(rows)), encoding="utf-8")
    return {
        "name": "icdar",
        "words": str(root / "words" / "train.txt"),
        "pages": str(root / "pages"),
        "separator": "\t",
        "dev_fraction": 0.05,
        "test_fraction": 0.05,
        "langs": ["hi"],
        "script": "handwritten",
        "line_words": [2, 2],
        "word_gap": [0.5, 0.5],
        "line_variants": 1,
    }


@pytest.mark.parametrize(
    ("level", "count", "first_text"),
    [("word", 10, "क"), ("line", 4, "क ख"), ("region", 2, "क ख ग घ ङ")],
)
def test_icdar24_levels_share_the_page_split(repo_tmp, level, count, first_text):
    source = {**_icdar_archive(repo_tmp / "raw"), "level": level}
    out = repo_tmp / level

    assert icdar24.convert(source, out, workers=2) == count

    records = read_crops(out)
    assert records[0].text == normalize_text(first_text)
    for r in records:
        page = r.id.split("/")[1].split("_")[0]
        assert r.split == icdar24.page_split(page, 0.05, 0.05) and r.level == level
        assert (out / r.image).is_file()


def test_icdar24_lines_stitch_runs_in_page_order_and_drop_the_short_tail(repo_tmp):
    source = {**_icdar_archive(repo_tmp / "raw"), "level": "line"}
    icdar24.convert(source, repo_tmp / "lines", workers=1)

    records = [r for r in read_crops(repo_tmp / "lines") if r.id.startswith("icdar/101_")]
    assert [r.text for r in records] == ["क ख", "ग घ"]  # word 5 alone is shorter than 2: dropped
    with Image.open(repo_tmp / "lines" / records[0].image) as line:
        assert line.size == (11 + 12 + 5, 10)  # widths + gap (0.5 × the taller crop), max height


def test_icdar24_sources_share_one_split():
    data = tomllib.loads(Path("configs/data/training_data.toml").read_text(encoding="utf-8"))
    icdar = [s for s in data["sources"] if s["converter"] == "icdar24"]
    for lang in {tuple(s["langs"]) for s in icdar}:  # each language: words, lines and pages
        levels = sorted(s["level"] for s in icdar if tuple(s["langs"]) == lang)
        assert levels == ["line", "region", "word"], lang
    assert len({(s["dev_fraction"], s["test_fraction"]) for s in icdar}) == 1


def test_page_split_is_stable_and_near_its_fractions():
    splits = [icdar24.page_split(str(i), 0.05, 0.05) for i in range(4000)]
    assert splits == [icdar24.page_split(str(i), 0.05, 0.05) for i in range(4000)]
    assert 0.04 < splits.count("dev") / 4000 < 0.06
    assert 0.04 < splits.count("test") / 4000 < 0.06


@pytest.mark.parametrize(
    ("tokenized", "text"),
    [
        ("part . The rest were well chosen ,", "part. The rest were well chosen,"),
        ("testily : ' My wife ( or so ) ?", "testily: ' My wife (or so)?"),
        ('Tears ... Plus " The Key . "', 'Tears... Plus " The Key. "'),  # quotes stay as given
        ("of Nestle's 15,416", "of Nestle's 15,416"),
    ],
)
def test_iam_detokenize(tokenized, text):
    assert iam_parquet.detokenize(tokenized) == text


def test_iam_parquet_converts_rows_and_reports_bad_ones(repo_tmp):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    jpeg = repo_tmp / "line.jpg"
    Image.new("L", (40, 8), 255).save(jpeg)
    images = [{"bytes": jpeg.read_bytes(), "path": None}, {"bytes": b"not an image", "path": None}]
    table = pa.table({"text": ["part . The", "lost"], "image": images})
    pq.write_table(table, repo_tmp / "train.parquet")
    source = {
        "name": "iam_lines",
        "files": {"train": str(repo_tmp / "train.parquet")},
        "langs": ["en"],
        "script": "handwritten",
        "level": "line",
    }
    out = repo_tmp / "crops"

    with pytest.raises(ValueError, match="1 invalid rows"):
        iam_parquet.convert(source, out, workers=1)
    assert iam_parquet.convert({**source, "drop_invalid": True}, out, workers=1) == 1

    (record,) = read_crops(out)
    assert (record.id, record.split, record.text) == ("iam_lines/train/00001", "train", "part. The")
    assert Image.open(out / record.image).size == (40, 8)

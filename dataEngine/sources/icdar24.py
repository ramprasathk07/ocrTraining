"""ICDAR 2024 handwritten Hindi (ilocr.iiit.ac.in/icdar_2024_hwd), official training data only.

Its test sets have no labels, so dev and test are held out of the training pages, by page id.
- Task A words: `image/<page>_<n>.jpg<TAB><text>` in train.txt; n = the word's position on its page.
- Task B pages: <page>.jpg + <page>.txt, the page text only (no boxes, line breaks or order).
`level` picks the records:
- "word":   the word crops.
- "line":   no line boxes exist, so runs of `line_words` (min, max) consecutive words of one page
            are pasted side by side, `word_gap` (min, max) × line height apart: same writer, ink
            and paper, made-up spacing and baseline. `line_variants` different runs per page.
- "region": the whole page and its text.
The split is a hash of the page id, so a page's words, lines and page always share one split.
"""

import hashlib
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median_low

from PIL import Image

from dataEngine.parallel import parallel_map
from dataEngine.records import CropRecord, relative_path, write_jsonl
from dataEngine.sources.labelled_folder import (
    Row,
    invalid_rows,
    read_label_file,
    report_problems,
)
from dataEngine.text import normalize_text

log = logging.getLogger(__name__)

JPEG_QUALITY = 95  # stitched lines: near-lossless at about a third of PNG's size

Word = tuple[int, str, str]  # (position on the page, image path, text)


def page_split(page: str, dev_fraction: float, test_fraction: float) -> str:
    """Stable split for one page id, independent of which other pages exist."""
    x = int(hashlib.sha256(page.encode("utf-8")).hexdigest()[:8], 16) / 16**8
    if x < test_fraction:
        return "test"
    return "dev" if x < test_fraction + dev_fraction else "train"


def _page_of(image: str) -> str:
    """`image/10038_12.jpg` (word) or `10038.jpg` (page) -> `10038`."""
    stem = Path(image).stem
    return stem.rpartition("_")[0] or stem


def _page_text(path: Path) -> str:
    return " ".join(normalize_text(path.read_text(encoding="utf-8")).split())


def stitch(crops: list[Image.Image], gaps: list[int]) -> Image.Image:
    """Crops side by side, vertically centred, on their median corner (paper) colour."""
    height = max(c.height for c in crops)
    corners = [
        c.getpixel(xy)
        for c in crops
        for xy in ((0, 0), (c.width - 1, 0), (0, c.height - 1), (c.width - 1, c.height - 1))
    ]
    paper = tuple(median_low(channel) for channel in zip(*corners, strict=True))
    line = Image.new("RGB", (sum(c.width for c in crops) + sum(gaps), height), paper)
    x = 0
    for crop, gap in zip(crops, [*gaps, 0], strict=True):
        line.paste(crop, (x, (height - crop.height) // 2))
        x += crop.width + gap
    return line


def _stitch_page(job: tuple[str, list[Word], dict, Path]) -> list[tuple[str, str, Path, str]]:
    """(page, line id, image path, text) for every stitched line of one page."""
    page, words, source, images_dir = job
    low, high = source["line_words"]
    gap_low, gap_high = source["word_gap"]
    lines = []
    for variant in range(source["line_variants"]):
        rng = random.Random(f"{page}/{variant}")
        start = 0
        while start < len(words):
            run = words[start : start + rng.randint(low, high)]
            start += len(run)
            if len(run) < low:
                break  # the page's short tail
            crops = [Image.open(path).convert("RGB") for _, path, _ in run]
            height = max(c.height for c in crops)
            gaps = [round(rng.uniform(gap_low, gap_high) * height) for _ in crops[1:]]
            line_id = f"{page}_{variant}_{run[0][0]}"
            path = images_dir / f"{line_id}.jpg"
            stitch(crops, gaps).save(path, quality=JPEG_QUALITY)
            lines.append((page, line_id, path, " ".join(text for _, _, text in run)))
    return lines


def _lines(
    source: dict, base: Path, rows: list[Row], out_dir: Path, workers: int
) -> list[tuple[str, str, Path, str]]:
    by_page: dict[str, list[Word]] = defaultdict(list)
    for _, image, text in rows:
        page, _, n = Path(image).stem.rpartition("_")
        by_page[page].append((int(n), str(base / image), normalize_text(text)))
    for words in by_page.values():
        words.sort()
    pages_dir = Path(source["pages"])  # checks that n is the reading order
    texts = {p: pages_dir / f"{p}.txt" for p in by_page if (pages_dir / f"{p}.txt").is_file()}
    agree = sum(" ".join(t for _, _, t in by_page[p]) == _page_text(f) for p, f in texts.items())
    log.info(
        "%s: word order matches the page text on %d of %d pages", source["name"], agree, len(texts)
    )

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(page, words, source, images_dir) for page, words in sorted(by_page.items())]
    return [line for lines in parallel_map(_stitch_page, jobs, workers) for line in lines]


def convert(source: dict, out_dir: Path, workers: int) -> int:
    level = source["level"]
    if level == "region":
        base = Path(source["pages"])
        texts = sorted(base.glob("*.txt"))
        rows = [(i, f"{t.stem}.jpg", _page_text(t)) for i, t in enumerate(texts, start=1)]
    else:
        label = Path(source["words"])
        base, rows = label.parent, read_label_file(label, source["separator"])
    bad = invalid_rows(base, rows, workers)
    report_problems([{"line": n, "problem": p} for n, p in sorted(bad.items())], out_dir, source)
    rows = [row for row in rows if row[0] not in bad]

    if level == "line":
        items = _lines(source, base, rows, out_dir, workers)
    else:
        items = [(_page_of(image), Path(image).stem, base / image, text) for _, image, text in rows]
    records = [
        CropRecord(
            id=f"{source['name']}/{item_id}",
            image=relative_path(path, out_dir),
            text=normalize_text(text),
            langs=tuple(source["langs"]),
            script=source["script"],
            level=level,
            source=source["name"],
            split=page_split(page, source["dev_fraction"], source["test_fraction"]),
        )
        for page, item_id, path, text in items
    ]
    log.info("%s: %s", source["name"], dict(Counter(r.split for r in records)))
    return write_jsonl(out_dir / "records.jsonl", records)

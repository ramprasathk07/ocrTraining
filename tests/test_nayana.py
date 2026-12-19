import io
import json
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from dataEngine.records import read_crops
from dataEngine.sources.nayana import convert, document_split, transcript
from training.config import load_config
from training.data import plan_samples


def region(y, text):
    return dict(
        translated_text=text, english_text="unused", bbox=dict(xmin=0, xmax=32, ymin=y, ymax=y + 10)
    )


def test_page_order_and_split():
    regions = [region(15, "दूसरा"), region(0, "पहला")]
    assert transcript(regions, 32, 32, "hi") == "पहला\nदूसरा"
    wrapped = [region(0, "पहला\nभाग"), region(15, "दूसरा")]
    assert transcript(wrapped, 32, 32, "hi") == "पहला भाग\nदूसरा"  # one line per Hindi region
    for bad in [region(10, ""), region(5, "पाठ"), region(28, "पाठ")]:
        with pytest.raises(ValueError):
            transcript([regions[1], bad], 32, 32, "hi")
    english = [dict(english_text="Title\nline", bbox=dict(xmin=0, xmax=32, ymin=0, ymax=10))]
    assert transcript(english, 32, 32, "en") == "Title\nline"  # English breaks match the image
    with pytest.raises(ValueError, match="no en script"):
        transcript([dict(english_text="१२३", bbox=english[0]["bbox"])], 32, 32, "en")
    assert document_split("document_31_page_20", 10) == document_split("document_31_page_0", 10)


def test_parquet_hindi(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1500)  # 32x32 pages fit; 48 warns, 64 errors
    rows = []
    for i in range(43):  # page 40 is white: its labeled text is unreadable; 41-42 are oversized
        data = io.BytesIO()
        color = (i * 6, 0, 0) if i < 40 else "white" if i == 40 else "black"
        size = {41: 48, 42: 64}.get(i, 32)
        Image.new("RGB", (size, size), color).save(data, format="JPEG", quality=100)
        rows.append(
            {
                "image_id.txt": f"document_{i}_page_1",
                "jpg": {"bytes": data.getvalue()},
                "regions.json": [region(5, "हिन्दी")],
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train-00000-of-00082.parquet")
    out = tmp_path / "out"
    convert(dict(name="nayana_hi", lang="hi", root=tmp_path, shards=1, dev_percent=20), out, 1)
    records = read_crops(out)
    assert all(r.text_boxes == ((0, 5, 32, 15),) for r in records)
    assert {r.split for r in records} == {"train", "dev"}
    assert all(
        r.text == "हिन्दी" and r.level == "page" and (out / r.image).exists() for r in records
    )
    quality = json.loads((out / "quality.json").read_text())
    assert quality["total"] == 43
    assert quality["skipped"] == {"faint labeled region": 1, "oversized page": 2}
    assert len(records) == 40

    from scripts.check_nayana import check
    from tracking.lineage import sha256

    shard = tmp_path / "train-00000-of-00082.parquet"
    source = dict(
        name="nayana_hi",
        converter="nayana",
        lang="hi",
        root=tmp_path,
        shards=1,
        dev_percent=20,
        out_dir=out,
    )
    archive = dict(url=shard.name, sha256=sha256(shard))
    cfg = {"sources": [source], "downloads": [{"archives": [archive]}]}
    counts = check(cfg)
    assert (counts["filtered_faint"], counts["filtered_oversized"]) == (1, 2)
    (out / records[0].image).write_bytes(b"incorrect image")
    with pytest.raises(ValueError, match="Wrong image"):
        check(cfg)


def test_languages_share_document_split():
    for mode, held_out in (("pilot", 50), ("full", 10)):
        hi, en = (
            tomllib.loads(Path(f"configs/data/nayana_{lang}_{mode}.toml").read_text("utf8"))
            for lang in ("hi", "en")
        )
        assert hi["sources"][0]["dev_percent"] == en["sources"][0]["dev_percent"] == held_out
        assert len(en["downloads"][0]["archives"]) == en["sources"][0]["shards"]


def test_page_mix(warmup=1600, pages=480):
    cfg = load_config(
        Path("configs/stage1/1a_printed.toml"), [Path("configs/experiments/1a_nayana_pilot.toml")]
    )
    data = cfg.data
    assert data.sources[1].image.crop_mode and cfg.smoke.path == data.sources[1].path
    pools = [[SimpleNamespace(level=level)] for level in ["word", "page", "page"]]
    plan = plan_samples(
        pools,
        [s.share for s in data.sources],
        data.epoch_size,
        data.num_epochs,
        data.phases,
        cfg.train.seed,
    )
    assert not any(source for source, _ in plan[:warmup])
    drawn = Counter(source for source, _ in plan)
    assert drawn[1] == pages and drawn[2] == pages // 2  # Hindi 10%, English 5%

    control = load_config(
        Path("configs/stage1/1a_printed.toml"),
        [
            Path("configs/experiments/1a_nayana_pilot.toml"),
            Path("configs/experiments/1a_word_control.toml"),
        ],
    )
    assert [s.name for s in control.data.sources] == ["mozhi_hi"]
    assert control.data.epoch_size == cfg.data.epoch_size
    assert control.smoke.path == control.data.sources[0].path


def test_partial_page_input(tmp_path):
    from dataclasses import replace

    from dataEngine.records import CropRecord
    from dataEngine.tasks import crop_ocr
    from models.deepseek_ocr.inputs import load_image

    path = tmp_path / "page.png"
    Image.new("RGB", (9, 12), "black").save(path)
    record = CropRecord("x", path.name, "पाठ", ("hi",), "printed", "page", "nayana_hi", "train")
    with pytest.raises(ValueError, match="Reconvert"):
        crop_ocr(record, tmp_path)
    sample = crop_ocr(replace(record, text_boxes=((2, 1, 7, 4), (0, 6, 4, 9))), tmp_path)
    masked = load_image(sample.image, sample.text_boxes)
    assert masked.size == (9, 12)
    assert masked.getpixel((2, 1)) == masked.getpixel((3, 8)) == (0, 0, 0)
    assert masked.getpixel((7, 2)) == masked.getpixel((0, 5)) == (255, 255, 255)
    assert load_image(path).getpixel((0, 5)) == (0, 0, 0)
    with pytest.raises(ValueError, match="outside"):
        load_image(path, ((1, 0, 10, 2),))


def test_smoke_accounts_for_tile_cost(tmp_path):
    from dataEngine.tasks import TaskSample
    from models.deepseek_ocr.inputs import ImageConfig
    from training.smoke import longest_samples

    small = tmp_path / "small.png"
    large = tmp_path / "large.png"
    Image.new("RGB", (100, 100)).save(small)
    Image.new("RGB", (1600, 2400)).save(large)
    items = [TaskSample("read", "x" * 400, small), TaskSample("read", "y", large)]
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))
    assert longest_samples(
        items, lambda r, _: r, tmp_path, tokenizer, ImageConfig(1024, 768, True), 1
    ) == [items[1]]


def planned_passes(overlays, sizes, levels):
    """Times each source's train records are drawn by the config's sample plan."""
    cfg = load_config(Path("configs/stage1/1a_printed.toml"), [Path(o) for o in overlays])
    data = cfg.data
    pools = [[SimpleNamespace(level=v) for v in levels.get(s.name, ["page"])] for s in data.sources]
    shares = [s.share for s in data.sources]
    plan = plan_samples(
        pools, shares, data.epoch_size, data.num_epochs, data.phases, cfg.train.seed
    )
    assert abs(sum(shares) - 1) < 1e-9
    warmup = int(data.epoch_size * data.phases[0].fraction)
    words = {s.name for s in data.sources if "word" in levels.get(s.name, [])}
    assert {data.sources[i].name for i, _ in plan[:warmup]} <= words
    drawn = Counter(data.sources[i].name for i, _ in plan)
    return len(plan), {name: drawn[name] / size for name, size in sizes.items()}


def test_full_run_uses_every_source_at_most_three_times():
    # train records per source, measured or projected (Nayana: 86% kept, 10% of documents held out)
    sizes = dict(
        mozhi_hi=79753, line_ocr_real=3312, line_ocr_synth=52971, nayana_hi=35408, nayana_en=8600
    )
    levels = dict(mozhi_hi=["word"], line_ocr_real=["line"], line_ocr_synth=["line", "word"])
    total, passes = planned_passes(["configs/experiments/1a_full.toml"], sizes, levels)
    assert total == 354000
    assert all(p <= 3 for p in passes.values()), passes
    # English pages are a small replay: OCR-2 already reads English (decided 2026-12-19)
    assert all(p >= 1.5 for name, p in passes.items() if name != "nayana_en"), passes
    assert 0.8 <= passes["nayana_en"] < 1.5, passes


def test_ready_run_uses_server_sources_two_to_three_times():
    # measured on the server: 24,735 Nayana Hindi train pages after filtering
    overlays = ["configs/experiments/1a_full.toml", "configs/experiments/1a_ready.toml"]
    sizes = dict(mozhi_hi=79753, nayana_hi=24735)
    total, passes = planned_passes(overlays, sizes, dict(mozhi_hi=["word"]))
    assert total == 236000
    assert all(2 <= p <= 3 for p in passes.values()), passes

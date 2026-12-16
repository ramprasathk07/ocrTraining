"""Exercise moved data with the same paths and file layout as the GPU host."""

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

import tracking
from dataEngine.__main__ import run_crops
from dataEngine.storage import logical_path, read_config, storage_path
from evaluation import shortlist
from evaluation.__main__ import select_items
from training.config import load_config
from training.data import load_pools

STAGE = Path("configs/stage1/1a_printed.toml").resolve()
TRAIN = shortlist.TRAIN.resolve()
GOLDEN = shortlist.GOLDEN.resolve()
PUBLIC = shortlist.PUBLIC.resolve()
LOAD_ENV = tracking.load_env


def test_env_and_config_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Only the isolated test directory's .env is read.
    monkeypatch.setattr(tracking, "load_env", LOAD_ENV)
    monkeypatch.delenv("OCR_DATA_ROOT", raising=False)
    assert storage_path("outputs/data") == Path("outputs/data")
    root = tmp_path / "mounted volume"
    Path(".env").write_text(f'OCR_DATA_ROOT="{root.as_posix()}"\n', encoding="utf8")
    cfg = read_config(TRAIN)
    iam = next(s for s in cfg["sources"] if s["name"] == "iam_lines")
    assert Path(iam["files"]["test"]) == root / "downloads/iam_lines/test.parquet"
    assert all(Path(d["dest"]).is_relative_to(root) for d in cfg["downloads"])
    assert (
        Path(read_config(GOLDEN)["golden"]["overrides_file"])
        == root / "dataEngine/data/test_data/id_overrides.toml"
    )
    assert storage_path("configs/test.toml") == Path("configs/test.toml")
    assert storage_path(tmp_path / "explicit") == tmp_path / "explicit"
    assert load_config(STAGE).model.name_or_path == "deepseek-ai/DeepSeek-OCR-2"
    stage = load_config(STAGE.with_name("1m_multilingual.toml"))
    assert (
        Path(stage.model.name_or_path)
        == root / "outputs/runs/stage1b_handwritten/checkpoint-2000/merged"
    )
    assert (
        logical_path(stage.model.name_or_path)
        == "outputs/runs/stage1b_handwritten/checkpoint-2000/merged"
    )
    assert stage.smoke.path.is_relative_to(root)
    monkeypatch.setenv("OCR_DATA_ROOT", "relative")
    with pytest.raises(ValueError, match="absolute"):
        read_config(TRAIN)


def test_convert_train_eval_and_move(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OCR_DATA_ROOT", "")
    monkeypatch.setattr(shortlist, "PUBLIC", PUBLIC)
    monkeypatch.setattr(shortlist, "GOLDEN", GOLDEN)
    for split in ("train", "val", "test"):
        path = Path("downloads/mozhi_hi") / split
        path.mkdir(parents=True)
        Image.new("RGB", (40, 20), "white").save(path / "word.png")
        (path / f"{split}_gt.txt").write_text("word.png\tword\n", encoding="utf8")
    run_crops(read_config(TRAIN), "mozhi_hi", 1)
    # Exercise the same cohort fingerprint code with a miniature golden fixture.
    golden = Path("outputs/data/test/crops/golden_regions")
    golden.mkdir(parents=True)
    Image.new("RGB", (50, 30), "black").save(golden / "word.png")
    records = Path("outputs/data/crops/mozhi_hi/records.jsonl").read_text("utf8")
    record = json.loads(records.splitlines()[-1])
    record.update(image="word.png", source="golden_regions", split="test")
    (golden / "records.jsonl").write_text(json.dumps(record) + "\n", "utf8")
    before = shortlist.cohort("golden", 500)[1]
    root = tmp_path / "external"
    root.mkdir()
    for name in ("outputs", "downloads"):
        shutil.move(name, root / name)
    monkeypatch.setenv("OCR_DATA_ROOT", str(root))
    cfg = load_config(STAGE)
    assert cfg.train.output_dir == root / "outputs/runs/stage1a_printed"

    def tokenize(texts, **kwargs):
        return {"input_ids": [[1] for text in texts]}

    pools, _ = load_pools(cfg.data.sources, "train", tokenize, 100)
    assert (cfg.data.sources[0].path / pools[0][0].image).is_file()
    items, _ = select_items(cfg.raw, "test")
    assert len(items) == 1 and Path(items[0]["image"]).is_file()
    assert shortlist.cohort("golden", 500)[1] == before
    run_crops(read_config(TRAIN), "mozhi_hi", 1)
    assert not Path("outputs").exists()

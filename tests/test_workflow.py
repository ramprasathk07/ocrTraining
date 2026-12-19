import json
import os
import tomllib
from pathlib import Path

import pytest

import evaluation.__main__ as runner
from dataEngine.storage import merge_config
from evaluation.report import bootstrap_cer
from scripts.ci_guard import SECRET, forbidden
from scripts.publish_hf import prepare
from tracking.catalog import discover_runs, training_data
from tracking.lineage import provenance, read_lineage, require_clean, sha256, stamp
from tracking.promote import verify
from training.config import load_config
from training.validate_configs import main as validate

STAGE = Path("configs/stage1/1a_printed.toml")


def test_profiles(tmp_path):
    validate()
    base = {"a": {"b": 1, "c": [1]}}
    assert merge_config(base, {"a": {"c": [2]}}) == {"a": {"b": 1, "c": [2]}}
    assert base["a"]["c"] == [1]
    cfg = load_config(STAGE, [Path("configs/hardware/mi300x_192gb.toml")], "try1")
    assert cfg.train.output_dir.name == "try1" and cfg.train.per_device_batch_size == 32
    with pytest.raises(ValueError):
        load_config(STAGE, run_id="../x")
    path = tmp_path / "bad.toml"
    path.write_text("[train]\ntypo=3")
    with pytest.raises(TypeError):
        load_config(STAGE, [path])


def test_provenance_and_promotion(tmp_path):
    state = dict(dirty=True, commit="abc")
    with pytest.raises(SystemExit):
        require_clean(state, False)
    require_clean(state, True)
    cfg = load_config(STAGE)
    manifest = provenance(cfg, STAGE, [], state) | {"config": cfg.raw, "stage": cfg.raw["stage"]}
    folder = tmp_path / "run" / "checkpoint-1"
    folder.mkdir(parents=True)
    file = folder / "adapter_model.safetensors"
    file.write_bytes(b"abc")
    stamp(folder, manifest, 1)
    assert read_lineage(folder)["sha256"] == sha256(file)
    (run,) = discover_runs([], tmp_path)
    assert training_data(run)["global_batch"] == cfg.train.global_batch_size
    report = {"checkpoint_sha256": [None, sha256(file)], "gates": [[{"status": "pass"}]]}
    assert verify(folder, report)["step"] == 1
    for status in ("skipped", "fail", "pass (no before score)"):
        report["gates"][0][0]["status"] = status
        with pytest.raises(ValueError):
            verify(folder, report)
    with pytest.raises(ValueError):
        verify(folder, report, True)
    verify(folder, report, True, "documented exception")
    file.write_bytes(b"xyz")
    with pytest.raises(ValueError):
        verify(folder, report, True, "mismatch")


def test_release(repo_tmp):
    src = repo_tmp / "src"
    dest = repo_tmp / "dest"
    src.mkdir()
    dest.mkdir()
    cfg = tomllib.loads(Path("configs/releases/hindi_stage1a.toml").read_text())
    cfg["release_dir"] = str(src)
    for name in cfg["required_files"]:
        (src / name).write_text("YOUR-HF-REPO-ID")
    (src / "adapter_config.json").write_text(
        json.dumps(
            dict(
                peft_type="LORA",
                base_model_name_or_path=cfg["base_model"],
                revision=cfg["base_revision"],
            )
        )
    )
    cfg["adapter_sha256"] = sha256(src / "adapter_model.safetensors")
    (src / "SHA256SUMS.txt").write_text(cfg["adapter_sha256"] + "  adapter_model.safetensors")
    (src / ".env").write_text("private")
    prepare(cfg, dest)
    assert not (dest / ".env").exists()
    assert json.loads((dest / "adapter_config.json").read_text())["task_type"] == "CAUSAL_LM"
    assert (dest / "README.md").read_text() == cfg["repo_id"]
    (src / "lineage.json").write_text('{"privacy_tier":"private_golden"}')
    with pytest.raises(ValueError):
        prepare(cfg, dest)
    (src / "lineage.json").unlink()
    with pytest.raises(ValueError, match="lineage"):
        prepare(cfg | {"legacy_release": False}, dest)


def test_lineage_survives_storage_move(tmp_path, monkeypatch):
    state = dict(dirty=False, commit="abc")
    hashes = []
    for mount in ("a", "b"):
        monkeypatch.setenv("OCR_DATA_ROOT", str(tmp_path / mount))
        stage = Path("configs/stage1/1b_handwritten.toml")  # parent is a local merged model
        manifest = provenance(load_config(stage), stage, [], state)
        hashes.append(manifest["resolved_config_sha256"])
        assert not Path(manifest["parent_model"]["path"]).is_absolute()
    assert hashes[0] == hashes[1]


def test_resume_allows_runtime_changes_only():
    from tracking.lineage import recipe_digest

    raw = load_config(STAGE).raw
    before = json.dumps(raw, sort_keys=True)
    faster = json.loads(before)
    faster["model"]["attn_implementation"] = "eager"
    faster["train"].update(per_device_batch_size=2, eval_steps=1, save_steps=1)
    faster["data"]["num_workers"] = 1
    assert recipe_digest(faster) == recipe_digest(raw)
    faster["train"]["learning_rate"] = 1.0
    assert recipe_digest(faster) != recipe_digest(raw)
    assert json.dumps(raw, sort_keys=True) == before  # the digest does not edit the config


def test_guard():
    for name in ("dataEngine/data/page.png", "report/x/report_test.md", ".env", "x/m.safetensors"):
        assert forbidden(name)
    assert not forbidden("report/prompts/history.jsonl")
    assert SECRET.search(b"hf_" + b"x" * 35)


def test_locked_and_cache(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        runner.main(["--config", "missing", "--split", "test"])
    raw = load_config(STAGE).raw
    file = tmp_path / "adapter_model.safetensors"
    file.write_bytes(b"x")
    first = runner.fingerprint([], raw, str(tmp_path))
    os.utime(file, (1000, 1000))
    assert first == runner.fingerprint([], raw, str(tmp_path))
    file.write_bytes(b"y")
    assert first != runner.fingerprint([], raw, str(tmp_path))


def test_gate_and_bootstrap(tmp_path):
    raw = load_config(STAGE).raw
    raw["eval"].update(report_dir=str(tmp_path), prompts_dir=str(tmp_path / "prompts"))
    p = dict(
        source="mozhi_hi",
        script="printed",
        langs=["hi"],
        task="crop_ocr",
        target="abc",
        prediction="abd",
        writer_group="a",
    )
    result = bootstrap_cer([p, p], 50, 1)["mozhi_hi"]
    assert result["units"] == 1 and result["ci95"] == [1 / 3, 1 / 3]
    with pytest.raises(SystemExit, match=str(runner.GATE_EXIT)):
        runner.write_report(raw, "dev", ["start"], [[p]], [], bootstrap=5, fail_on_gate=True)
    assert (tmp_path / "report_dev.json").exists()

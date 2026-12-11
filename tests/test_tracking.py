import json
import os

import pytest

import tracking
from tracking import load_env  # the real one: conftest swaps tracking.load_env for a no-op

TEST_VARS = ["MLFLOW_EXPERIMENT_NAME", "FROM_ENV", "QUOTED"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for variable in TEST_VARS:
        monkeypatch.delenv(variable, raising=False)


def test_load_env_reads_values_and_keeps_the_shell(repo_tmp, monkeypatch):
    env = repo_tmp / ".env"
    env.write_text(
        "# comment\n\nWANDB_API_KEY=abc=123\nexport QUOTED='a b'\nFROM_ENV=file\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FROM_ENV", "shell")
    load_env(env)
    assert os.environ["WANDB_API_KEY"] == "abc=123"
    assert os.environ["QUOTED"] == "a b"
    assert os.environ["FROM_ENV"] == "shell"
    assert tracking.enabled() == ["wandb"]


def test_load_env_without_file(repo_tmp):
    load_env(repo_tmp / "missing.env")
    assert tracking.enabled() == []


def test_flatten_keeps_numbers_with_valid_names():
    scores = {
        "script=handwritten|lang=hi": {"cer": 0.5, "n": 3, "flag": True, "note": "x", "b": None},
        "source=pages": {"ap50": {"text": 0.25}},
    }
    assert tracking.flatten(scores) == {
        "script.handwritten/lang.hi/cer": 0.5,
        "script.handwritten/lang.hi/n": 3.0,
        "source.pages/ap50/text": 0.25,
    }


def test_gate_metrics():
    gates = [
        {"group": "source=a", "metric": "cer", "status": "pass"},
        {"group": "lang=hi", "metric": "cer", "status": "fail: rose 0.02"},
        {"group": "lang=en", "metric": "cer", "status": "skipped: group not evaluated"},
    ]
    assert tracking.gate_metrics(gates) == {
        "gate/source.a/cer": 1.0,
        "gate/lang.hi/cer": 0.0,
        "gates_failed": 1.0,
    }


def _eval_inputs(repo_tmp):
    raw = {"name": "stage1a_printed", "stage": {"id": "1A"}}
    report = repo_tmp / "report_dev.json"
    report.write_text(json.dumps({"scores": []}), encoding="utf-8")
    scores = [{"source=a": {"cer": 0.4, "n": 2}}, {"source=a": {"cer": 0.1, "n": 2}}]
    gates = [[{"group": "source=a", "metric": "cer", "status": "pass"}]]
    return raw, ["start", "runs/checkpoint-2"], ["base", "runs/checkpoint-2"], scores, gates, report


def test_log_eval_without_trackers_does_nothing(repo_tmp):
    raw, labels, paths, scores, gates, report = _eval_inputs(repo_tmp)
    tracking.log_eval(raw, "dev", labels, paths, scores, gates, report)  # no import, no error


def test_log_eval_to_mlflow(repo_tmp, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    # A folder store is enough to check the calls (MLflow 3 needs the opt-in; servers use SQLite)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (repo_tmp / "mlruns").resolve().as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test")
    raw, labels, paths, scores, gates, report = _eval_inputs(repo_tmp)
    tracking.log_eval(raw, "dev", labels, paths, scores, gates, report)

    runs = mlflow.search_runs(experiment_names=["test"], order_by=["params.checkpoint"])
    assert list(runs["params.checkpoint"]) == ["runs/checkpoint-2", "start"]
    assert list(runs["params.role"]) == ["after", "before"]
    assert list(runs["metrics.source.a/cer"]) == [0.1, 0.4]
    assert list(runs["metrics.gate/source.a/cer"].fillna(-1)) == [1.0, -1]
    assert set(runs["tags.kind"]) == {"eval"} and set(runs["tags.stage"]) == {"1A"}
    artifacts = mlflow.artifacts.list_artifacts(run_id=runs["run_id"][0])
    assert [a.path for a in artifacts] == ["report_dev.json"]


def test_catalog_matches_reports_to_checkpoints(repo_tmp):
    from tracking.catalog import read_reports

    report_dir = (repo_tmp / "report").as_posix()
    config = (
        f'name = "e"\n[model]\nname_or_path = "runs/copy-5/merged"\n'
        f'[eval]\nreport_dir = "{report_dir}"\n'
        '[[eval.sources]]\nname = "a"\n[[eval.sources]]\nname = "b"\n'
    )
    for name in ["a.toml", "b.toml"]:  # two configs, one report_dir: read once
        (repo_tmp / name).write_text(config, encoding="utf-8")
    (repo_tmp / "report").mkdir()
    start = {"all": {"cer": 0.5, "n": 2}, "source=a": {"n": 2}}
    report = {
        "checkpoints": ["start", "runs/checkpoint-9"],
        "scores": [start, {"all": {"cer": 0.1, "n": 2}}],
        "skipped": ["b"],
    }
    (repo_tmp / "report" / "report_dev.json").write_text(json.dumps(report), encoding="utf-8")

    reports = read_reports([(repo_tmp / "*.toml").as_posix()], {"runs/copy-5": "runs/checkpoint-5"})
    assert list(reports) == ["e/dev"]
    report = reports["e/dev"]
    assert report["start"] == "runs/checkpoint-5"  # merged suffix dropped, then the alias
    assert report["rows"] == {
        "runs/checkpoint-5": start,
        "runs/checkpoint-9": {"all": {"cer": 0.1, "n": 2}},
    }
    assert report["profile"] == {"split": "dev", "items": 2, "sources": {"a": 2}}
    assert report["config"] == (repo_tmp / "a.toml").as_posix() and len(report["digest"]) == 12


def test_catalog_score_metrics_split_headline_from_groups():
    from tracking.catalog import score_metrics

    headline, groups = score_metrics("e/dev", {"all": {"cer": 0.1}, "lang=hi": {"cer": 0.2}})
    assert headline == {"e/dev/cer": 0.1}
    assert groups == {"e/dev/lang.hi/cer": 0.2}


def test_catalog_columns_merge_reports_of_one_test_set():
    from tracking.catalog import set_columns

    reports = {
        "a/test": {"rows": {"base": {}}},
        "b/test": {"rows": {"r/ckpt-1": {}}},
        "c/dev": {"rows": {}},
    }
    set_columns(reports, {"a/test": "golden/test", "b/test": "golden/test"})
    assert [r["column"] for r in reports.values()] == ["golden/test", "golden/test", "c/dev"]

    reports["b/test"]["rows"]["base"] = {}  # one checkpoint in one column twice: ambiguous
    with pytest.raises(ValueError, match="share the column"):
        set_columns(reports, {"a/test": "golden/test", "b/test": "golden/test"})
    set_columns(reports, {"later/test": "golden/test"})  # not evaluated yet: a warning only
    assert reports["a/test"]["column"] == "a/test"


def test_catalog_top_checkpoints_by_score_then_dev_loss():
    from pathlib import Path

    from tracking.catalog import pick_top

    folders = [Path(f"runs/r/checkpoint-{s}") for s in (100, 200, 300, 400)]
    states = {
        folders[0]: {"log_history": [{"step": 100, "eval_loss": 0.9}]},
        folders[1]: {"log_history": [{"step": 200, "eval_loss": 0.5}]},
        folders[2]: {"log_history": []},
        folders[3]: {"log_history": [{"step": 400, "eval_loss": 0.1}]},
    }
    rows = {"r/checkpoint-300": {"all": {"one_minus_ned": 0.7}}}
    assert [f.name for f in pick_top(folders, states, rows, 3)] == [
        "checkpoint-300",  # scored beats dev loss
        "checkpoint-400",
        "checkpoint-200",
    ]


def test_catalog_training_numbers_at_a_step():
    from tracking.catalog import at_step

    history = [
        {"step": 10, "loss": 2.0, "learning_rate": 1e-4},
        {"step": 20, "loss": 1.0, "learning_rate": 5e-5},
        {"step": 20, "eval_loss": 0.9},
        {"step": 30, "loss": 0.5},
    ]
    assert at_step(history, 20) == {"train/loss": 1.0, "train/learning_rate": 5e-5, "dev/loss": 0.9}
    assert at_step(history, 25) == {"train/loss": 1.0, "train/learning_rate": 5e-5}

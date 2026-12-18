import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluation.shortlist as suite
import scripts.evaluate_wandb_latest as runner
from tracking.import_bundle import populate
from tracking.shortlist import WEIGHTS, candidates, file_digest, select


def artifact(step, digest, loss=None, final=False):
    state = dict(global_step=step, log_history=[dict(step=step - 1, eval_loss=0.0001)])
    if loss is not None:
        state["log_history"].append(dict(step=step, eval_loss=loss))

    def download(root):
        path = Path(root) / "trainer_state.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state))
        return path

    entries = {WEIGHTS: SimpleNamespace(digest=digest), "adapter_config.json": None}
    if not final:
        entries["trainer_state.json"] = None
    return SimpleNamespace(
        type="model",
        name="model-name:v0",
        qualified_name=f"team/p/model:v{step}-{final}",
        aliases=[f"checkpoint_global_step_{step}"],
        metadata={"final_model": final, "eval/loss": 0.01},
        manifest=SimpleNamespace(entries=entries),
        get_entry=lambda name: SimpleNamespace(download=download),
    )


def test_ranking_and_final_dedup(tmp_path):
    artifacts = [
        artifact(10, "a", 0.6),
        artifact(20, "b", 0.5),
        artifact(30, "c"),
        artifact(40, "d"),
        artifact(40, "d", final=True),
        artifact(50, "e"),
        artifact(60, "f"),
    ]
    run = SimpleNamespace(
        logged_artifacts=lambda: artifacts,
        scan_history=lambda keys: [{"train/global_step": 30, "eval/loss": 0.2}],
    )
    rows = candidates(run, tmp_path, {"a": {"rank_by": "dev", "one_minus_ned": 0.85}})
    assert len(rows) == 6
    chosen = [r for r, _ in select(rows, 5)]
    assert [r["step"] for r in chosen] == [10, 30, 20, 60, 50]
    assert chosen[-1]["selection"] == "unscored"


def test_balanced_and_downloads(monkeypatch):
    items = [dict(source=s, image=f"{s}{i}") for s in "abc" for i in range(300)]
    sample = suite.balanced(items, 500)
    assert len({i["image"] for i in sample}) == 500
    assert [i["source"] for i in sample[:3]] == list("abc")
    with pytest.raises(ValueError):
        suite.balanced(items[:10] * 100, 500)
    calls = []
    monkeypatch.setattr(suite.subprocess, "run", lambda args, check: calls.append(args))
    suite.prepare("public", 2)
    downloads = {c[-1] for c in calls if "download" in c}
    assert {"icdar24_hw", "icdar24_hw_words"} <= downloads
    assert downloads <= {d["name"] for d in suite.config(suite.TRAIN)["downloads"]}
    assert len(downloads) == 6


def test_four_categories_and_baselines(tmp_path, monkeypatch):
    from collections import Counter

    from evaluation.report import score

    monkeypatch.chdir(tmp_path)
    items = []
    for source, lang, script in [
        ("mozhi_hi", "hi", "printed"),
        ("iiit_hw_dev", "hi", "handwritten"),
        ("icdar24_hw_lines", "hi", "handwritten"),
        ("icdar24_en_words", "en", "handwritten"),
        ("iam_lines", "en", "handwritten"),
    ]:
        for i in range(12):
            key = f"{source}/{i}"
            items.append(
                dict(
                    id=key,
                    source=source,
                    langs=[lang],
                    script=script,
                    image=key,
                    task="crop_ocr",
                    target=f"English test line {i}",
                )
            )
    sample = suite.sample_categories(items, 6, 1234)
    assert Counter(i["source"] for i in sample) == {
        "mozhi_hi": 6,
        "iiit_hw_dev": 3,
        "icdar24_hw_lines": 3,
        "icdar24_en_words": 3,
        "iam_lines": 3,
        "en_printed_lines": 6,
    }
    assert sample == suite.sample_categories(items, 6, 1234)
    written = {i["target"] for i in sample if i["source"] == "iam_lines"}
    for i in sample:
        if i["source"] == "en_printed_lines":
            assert i["target"] not in written
            assert Path(i["image"]).is_file()
    metrics = score([i | dict(prediction=i["target"]) for i in sample])
    for lang in ("hi", "en"):
        for script in ("printed", "handwritten"):
            assert metrics[f"script={script}|lang={lang}"]["n"] == 6
    with pytest.raises(ValueError, match="Insufficient separate"):
        suite.sample_categories(items, 10, 1234)
    assert {r["artifact"] for r in runner.references()} == {
        "deepseek-ai/DeepSeek-OCR",
        "deepseek-ai/DeepSeek-OCR-2",
        "baidu/Unlimited-OCR",
        "baidu/Unlimited-OCR-2",
    }


def test_two_projects_resume_and_import(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE", tmp_path / "cache")
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": runner.BASE})
    )
    (folder / WEIGHTS).write_bytes(b"mock")

    def runs(path):
        a = artifact(100, file_digest(folder / WEIGHTS), 0.2)
        a.qualified_name = path + "/model:v1"
        return [
            SimpleNamespace(
                project=path.split("/")[1],
                entity="team",
                job_type="train",
                id="r",
                name="train",
                logged_artifacts=lambda: [a],
            )
        ]

    api = SimpleNamespace(
        projects=lambda entity: [SimpleNamespace(name="p1"), SimpleNamespace(name="p2")], runs=runs
    )
    args = SimpleNamespace(
        entity="team",
        run=None,
        project=None,
        top=5,
        baselines=False,
        plan=False,
        output=tmp_path / "bundle.json",
        skip_data_prep=True,
        test_size=500,
        nproc=1,
    )
    monkeypatch.setattr(runner, "download", lambda a: folder)
    monkeypatch.setattr(
        runner,
        "cohort",
        lambda name, size: (
            [{"target": "SECRET"}],
            {
                "n": 2000 if name == "public" else 538,
                "digest": "a" * 64,
                "categories": dict.fromkeys(suite.CATEGORIES, 500) if name == "public" else {},
            },
        ),
    )
    calls = []

    def evaluate(row, folder, name, profile, *args):
        calls.append(name)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return {"all": {"n": profile["n"], "cer": 0.3}}

    monkeypatch.setattr(runner, "evaluate", evaluate)
    with pytest.raises(SystemExit, match="Partial"):
        runner.execute(api, args)
    runner.execute(api, args)
    assert calls == ["public", "public", "golden", "golden", "golden"]
    args.test_size = 125
    with pytest.raises(SystemExit, match="categories"):
        runner.execute(api, args)
    assert "SECRET" not in args.output.read_text()
    bundle = json.loads(args.output.read_text())
    assert bundle["complete"]
    assert len(bundle["results"]) == 2
    mlflow = pytest.importorskip("mlflow")
    client = mlflow.MlflowClient(tracking_uri="sqlite:///" + (tmp_path / "test.db").as_posix())
    eid = client.create_experiment("test", artifact_location=(tmp_path / "artifacts").as_uri())
    assert populate(client, bundle, "test") == 2
    assert populate(client, bundle, "test") == 0
    assert len(client.search_logged_models([eid])) == 2
    assert client.search_runs([eid])[0].data.metrics["golden/test/cer"] == 0.3


@pytest.mark.parametrize("external", [False, True])
def test_worker_scores_and_caches(tmp_path, monkeypatch, external):
    pytest.importorskip("accelerate")
    from evaluation import __main__ as engine

    if external:
        monkeypatch.setenv("OCR_DATA_ROOT", str(tmp_path))
    folder = tmp_path / "outputs/wandb_checkpoints/adapter"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text("{}")
    (tmp_path / "sample.png").write_bytes(b"sample")
    item = dict(
        id="1",
        source="sample",
        target="abc",
        langs=["en"],
        script="printed",
        image=str(tmp_path / "sample.png"),
        prompt="read",
        task="crop_ocr",
        max_new_tokens=10,
        image_cfg=dict(base_size=1024, image_size=768, crop_mode=False),
    )
    items = tmp_path / "items.json"
    runner.write(items, [item])
    monkeypatch.setattr(engine, "load_tokenizer", lambda cfg: None)
    model = SimpleNamespace(to=lambda device: SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(engine, "load_model", lambda cfg, adapter: model)
    monkeypatch.setattr(engine, "generate_text", lambda *args: ("abc", True))

    def execute_worker(cmd, **kwargs):
        job = json.loads(Path(cmd[-1]).read_text())
        assert Path(job["checkpoint"]) == folder
        if external:
            assert Path(job["raw"]["model"]["name_or_path"]) == tmp_path / runner.PRINTED
        suite.worker(job)

    monkeypatch.setattr(runner.subprocess, "run", execute_worker)
    model_cfg = runner.MODEL | {"name_or_path": runner.PRINTED} if external else runner.MODEL
    adapter = str(folder.relative_to(tmp_path)) if external else str(folder)
    args = ({"model": model_cfg}, adapter, "public", {"n": 1}, items, 1)
    scores = runner.evaluate(*args)
    assert scores["all"]["exact_match"] == 1
    monkeypatch.setattr(engine, "load_model", None)
    assert runner.evaluate(*args) == scores

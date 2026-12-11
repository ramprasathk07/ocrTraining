"""Evaluate recent W&B checkpoint artifacts and reference models, then export score JSON.

Run from the repository root on the GPU server, for example:

    python scripts/evaluate_wandb_latest.py --run entity/project/run_id \\
        --eval-config configs/stage1/1m_multilingual.toml --split test

W&B must have model artifacts for the run. For per-save uploads, training must have used
WANDB_LOG_MODEL=checkpoint. This script deliberately disables tracker logging in its child
evaluation processes: the JSON bundle is intended to be copied elsewhere and imported into
MLflow after review. Public eval sources are downloaded and converted automatically. Golden
test pages require the team's private/manual source files under dataEngine/data/test_data/src_golden.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import tracking


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WANDB_PROJECT = "hindi-doc-ocr"
BASELINE_CONFIGS = {
    "deepseek_ocr1": "outputs/eval/ref_dsocr1_golden.toml",
    "deepseek_ocr2": "outputs/eval/base_golden_test_3060.toml",
    "unlimited_ocr1": "outputs/eval/ref_uocr1_golden.toml",
    "unlimited_ocr2": "outputs/eval/ref_uocr2_golden.toml",
}


def artifact_step(artifact) -> int | None:
    """Get checkpoint step from W&B artifact metadata or its name."""
    metadata = artifact.metadata or {}
    for key in ("global_step", "step", "checkpoint_step"):
        value = metadata.get(key)
        if value is not None and str(value).isdigit():
            return int(value)
    match = re.search(r"checkpoint[-_](\d+)", artifact.name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def latest_model_artifacts(run_path: str | None, project: str, entity: str | None, count: int):
    try:
        import wandb
    except ImportError as exc:
        raise SystemExit("Install W&B on the server: pip install 'wandb>=0.18,<0.20'") from exc

    api = wandb.Api()
    if run_path:
        run = api.run(run_path)
        candidates = [run]
    else:
        entity = entity or getattr(api.viewer, "username", None)
        if not entity:
            raise SystemExit("Set WANDB_ENTITY in .env or pass --entity for W&B run discovery.")
        path = f"{entity}/{project}"
        candidates = list(api.runs(path, order="-created_at", per_page=100))
        candidates = [run for run in candidates if getattr(run, "job_type", None) == "train"]
        if not candidates:
            raise SystemExit(
                f"No W&B training runs found in {path}. Set WANDB_ENTITY/WANDB_PROJECT, "
                "or pass --run entity/project/run-id."
            )

    run, artifacts = None, []
    for candidate in candidates:
        models = [a for a in candidate.logged_artifacts() if a.type == "model"]
        if models:
            run, artifacts = candidate, models
            break
    if run is None:
        raise SystemExit(
            "No model artifacts found on the latest W&B training run(s). Enable "
            "WANDB_LOG_MODEL=checkpoint during training (or log checkpoint artifacts)."
        )
    # Prefer explicit checkpoint-number metadata/name. Fall back to artifact creation time.
    artifacts.sort(
        key=lambda a: (
            artifact_step(a) is not None,
            artifact_step(a) if artifact_step(a) is not None else 0,
            a.created_at or "",
        ),
        reverse=True,
    )
    return run, artifacts[:count]


def report_path(config_path: Path, split: str) -> Path:
    import tomllib

    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return ROOT / raw["eval"]["report_dir"] / f"report_{split}.json"


def prepare_datasets(eval_config: Path, workers: int, include_golden: bool) -> None:
    """Download public source archives and generate records needed by the eval suite."""
    import tomllib

    raw_eval = tomllib.loads(eval_config.read_text(encoding="utf-8"))
    source_names = {source["name"] for source in raw_eval["eval"]["sources"]}
    train_cfg_path = ROOT / "configs/data/training_data.toml"
    test_cfg_path = ROOT / "configs/data/test_data.toml"
    train_cfg = tomllib.loads(train_cfg_path.read_text(encoding="utf-8"))
    test_cfg = tomllib.loads(test_cfg_path.read_text(encoding="utf-8"))
    train_sources = {source["name"] for source in train_cfg["sources"]}
    test_sources = {source["name"] for source in test_cfg["sources"]}

    def cli(*args: str) -> None:
        subprocess.run([sys.executable, "-m", "dataEngine", *args], cwd=ROOT, check=True)

    # Golden pages are private/manual input. Convert them if already present; otherwise
    # dataEngine reports the expected local folder and stops clearly.
    if include_golden or {"golden_regions", "golden_pages"} & source_names:
        cli("--config", "configs/data/test_data.toml", "golden")
        cli("--config", "configs/data/test_data.toml", "split")
        cli("--config", "configs/data/test_data.toml", "--workers", str(workers),
            "crops", "--source", "golden_regions")

    # Public datasets are fetched with checksum verification and converted from the canonical
    # training-data config. Its source names match the eval suite's source names.
    for name in sorted(source_names & train_sources):
        cli("--config", "configs/data/training_data.toml", "download", "--source", name)
        cli("--config", "configs/data/training_data.toml", "--workers", str(workers),
            "crops", "--source", name)

    # Catch mismatched suite names early instead of starting a long model load before failure.
    available = train_sources | test_sources
    unknown = source_names - available - {"golden_regions", "golden_pages"}
    if unknown:
        raise SystemExit(f"No data preparation config for eval source(s): {sorted(unknown)}")


def run_evaluation(config: Path, split: str, checkpoint: str | None, nproc: int) -> dict:
    command = [sys.executable, "-m", "evaluation", "--config", str(config), "--split", split]
    if checkpoint is not None:
        command += ["--checkpoint", checkpoint]

    env = os.environ.copy()
    # Keep eval results local; metrics are exported in the bundle for later MLflow import.
    # Empty values also prevent tracking.load_env() from restoring entries from .env.
    for key in ("WANDB_API_KEY", "MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME"):
        env[key] = ""
    if nproc > 1:
        command = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", *command[1:]]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    path = report_path(config, split)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation completed but report is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    tracking.load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Optional W&B run path; defaults to latest training run")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", DEFAULT_WANDB_PROJECT))
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY") or None)
    parser.add_argument("--eval-config", required=True, type=Path, help="Suite for W&B checkpoints")
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--latest", type=int, default=5, help="Number of newest checkpoint artifacts")
    parser.add_argument("--nproc", type=int, default=1, help="GPU process count; default 1")
    parser.add_argument("--workers", type=int, default=8, help="CPU workers for data conversion")
    parser.add_argument("--output", type=Path, default=Path("outputs/eval/mlflow_import_bundle.json"))
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-data-prep", action="store_true",
                        help="Use existing converted eval data; default downloads/prepares it")
    parser.add_argument("--baseline-config", action="append", default=[], metavar="NAME=PATH",
                        help="Override/add baseline config; repeatable")
    args = parser.parse_args()
    if args.latest < 1 or args.nproc < 1:
        parser.error("--latest and --nproc must be positive")

    eval_config = (ROOT / args.eval_config).resolve()
    if not eval_config.is_file():
        parser.error(f"Evaluation config not found: {eval_config}")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.skip_data_prep:
        prepare_datasets(eval_config, args.workers, include_golden=not args.skip_baselines)
    run, artifacts = latest_model_artifacts(args.run, args.project, args.entity, args.latest)
    run_path = args.run or f"{run.entity}/{run.project}/{run.id}"
    bundle = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "wandb": {"run_path": run_path, "run_name": run.name, "run_id": run.id},
        "split": args.split,
        "checkpoint_eval_config": str(eval_config.relative_to(ROOT)),
        "results": [],
    }

    artifact_root = ROOT / "outputs" / "wandb_checkpoints" / run.id
    artifact_root.mkdir(parents=True, exist_ok=True)
    for index, artifact in enumerate(artifacts, start=1):
        destination = artifact_root / f"{index:02d}_{artifact.name.replace(':', '_')}"
        destination.mkdir(parents=True, exist_ok=True)
        downloaded = Path(artifact.download(root=str(destination))).resolve()
        step = artifact_step(artifact)
        scores = run_evaluation(eval_config, args.split, str(downloaded), args.nproc)
        bundle["results"].append({
            "name": f"{run.name or run.id}/checkpoint-{step if step is not None else artifact.version}",
            "role": "finetuned_checkpoint",
            "checkpoint_step": step,
            "wandb_artifact": artifact.qualified_name,
            "scores": scores,
        })

    if not args.skip_baselines:
        configs = dict(BASELINE_CONFIGS)
        for value in args.baseline_config:
            name, sep, path = value.partition("=")
            if not sep or not name or not path:
                parser.error(f"Invalid --baseline-config {value!r}; expected NAME=PATH")
            configs[name] = path
        for name, path in configs.items():
            config = (ROOT / path).resolve()
            if not config.is_file():
                raise FileNotFoundError(f"Baseline config missing: {config}")
            scores = run_evaluation(config, args.split, None, args.nproc)
            bundle["results"].append({
                "name": name,
                "role": "baseline",
                "config": str(config.relative_to(ROOT)),
                "scores": scores,
            })

    output = (ROOT / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(bundle['results'])} result(s) to {output}")


if __name__ == "__main__":
    main()

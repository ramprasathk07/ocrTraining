"""Every checkpoint in one MLflow experiment: one dashboard across stages and machines.

`configs/checkpoints.toml` lists the training runs (checkpoint folder glob, stage, hardware,
training config + commit, notes). Per training run:
- a parent run: params from adapter_config.json and trainer_state.json, the whole training curve
  (loss, learning rate, grad norm, dev loss), every eval score as a series over checkpoint steps
  (step 0 = that eval's start model), its training data and a note with a checkpoint table;
- per checkpoint, a child run and a logged model (the experiment's Models tab: one row per
  checkpoint, CER / WER / exact / 1-NED columns per eval set). The child holds a note (what it
  is, where, how it scored, on which data), its training numbers at that step and every score
  group of every report_<split>.json that evaluated it.
Datasets (the runs' Dataset column): the training mix, read from the config at the commit the run
trained with, and every eval set with its sources and item counts. Reports are found through the
eval configs' [eval].report_dir and matched by checkpoint label. Re-running replaces every run and
model of the experiment. Weights are never uploaded: runs and models hold folder paths.
`--top N` writes a second experiment, `<experiment>-topN`, with child runs and models only for each
run's N best checkpoints (1-NED on the run's `rank_by` eval, then dev loss).

    python -m tracking.catalog --config configs/checkpoints.toml
    python -m tracking.catalog --config configs/checkpoints.toml --top 5
"""

import argparse
import glob
import hashlib
import json
import logging
import re
import subprocess
import time
import tomllib
from pathlib import Path

from dataEngine.storage import merge_config, storage_path
from tracking import flatten, load_env

log = logging.getLogger("tracking.catalog")
CURVES = {
    "loss": "train/loss",
    "learning_rate": "train/learning_rate",
    "grad_norm": "train/grad_norm",
    "eval_loss": "dev/loss",
}
HEADLINE = {
    "n": "n",
    "cer": "CER %",
    "wer": "WER %",
    "exact_match": "exact %",
    "one_minus_ned": "1-NED %",
}


def label(path: str | Path) -> str:
    """Checkpoint name as evaluation.__main__.label writes it (importing that loads torch)."""
    return "/".join(Path(path).parts[-2:])


def step_of(folder: Path) -> int:
    match = re.search(r"\d+$", folder.name)
    if not match:
        raise ValueError(f"{folder}: checkpoint folder name must end in its step number")
    return int(match.group())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def digest(value: object) -> str:
    """Short content hash: an MLflow dataset digest (36 characters at most)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def read_reports(patterns: list[str], aliases: dict[str, str]) -> dict[str, dict]:
    """{"<eval name>/<split>": {"description", "config", "profile", "digest", "start",
    "rows": {label: scores}}} from the report_dir of every eval config the patterns match."""
    reports, done = {}, set()
    configs = sorted({path for pattern in patterns for path in glob.glob(pattern, recursive=True)})
    for config in configs:
        raw = tomllib.loads(Path(config).read_text(encoding="utf-8"))
        if "report_dir" not in raw.get("eval", {}):
            continue
        if Path(config).parent.name == "experiments" and Path(config).name.startswith("1a_"):
            base = Path(config).parents[1] / "stage1/1a_printed.toml"
            raw = merge_config(tomllib.loads(base.read_text(encoding="utf8")), raw)
        # evals load the merged model; the catalog lists the adapter it was merged from
        start = label(re.sub(r"[/_]merged$", "", raw["model"]["name_or_path"]))
        for path in sorted(storage_path(raw["eval"]["report_dir"]).glob("report_*.json")):
            if path.resolve() in done:  # two configs can share one report_dir
                continue
            done.add(path.resolve())
            split = path.stem.removeprefix("report_")
            name = f"{raw['name']}/{split}"
            if name in reports:
                raise ValueError(f"{path}: eval name {name} is already used by another report")
            report = json.loads(path.read_text(encoding="utf-8"))
            first = report["scores"][0] if report["scores"] else {}
            profile = {
                "split": split,
                "items": first.get("all", {}).get("n"),
                "sources": {
                    s["name"]: first.get(f"source={s['name']}", {}).get("n")
                    for s in raw["eval"].get("sources", [])
                    if s["name"] not in report.get("skipped", [])
                },
            }
            labels = [start if c == "start" else c for c in report["checkpoints"]]
            reports[name] = {
                "description": raw.get("stage", {}).get("description", raw["name"]),
                "config": Path(config).as_posix(),
                "profile": profile,
                "digest": report.get("dataset_fingerprint", digest(profile)),
                "start": aliases.get(start, start),
                "rows": {
                    aliases.get(c, c): s for c, s in zip(labels, report["scores"], strict=True)
                },
            }
    return reports


def set_columns(reports: dict[str, dict], columns: dict[str, str]) -> None:
    """Each report's metric prefix: its own name, or a shared column for reports of one test set
    with one setting (so the Models tab shows them in one column, not one per eval config)."""
    if unknown := set(columns) - set(reports):  # a warning: evals may not have run yet
        log.warning("[columns] names reports that do not exist (yet): %s", sorted(unknown))
    seen = {}
    for name, report in reports.items():
        report["column"] = columns.get(name, name)
        for checkpoint in report["rows"]:
            if (key := (report["column"], checkpoint)) in seen:
                raise ValueError(
                    f"{checkpoint} is scored by both {seen[key]} and {name}, "
                    f"which share the column {report['column']}"
                )
            seen[key] = name


def discover_runs(runs, root):
    """Prefer saved recipes. Keep hand-entered hardware and notes for known locations."""
    runs = [dict(run) for run in runs]
    by_folder = {}
    for run in runs:
        if "checkpoints" in run:
            path = storage_path(run["checkpoints"])
            run["checkpoints"] = path.as_posix()
            by_folder[path.parent.resolve()] = run
    for folder in sorted(root.glob("*/checkpoint-*"), key=lambda p: p.name):
        info = read_json(folder / "lineage.json")
        manifest = read_json(folder / "run_manifest.json")
        if not info or not manifest:
            continue
        path = folder.parent.resolve()
        if path not in by_folder:
            run = dict(
                checkpoints=(folder.parent / "checkpoint-*").as_posix(),
                notes="From checkpoint lineage",
            )
            runs.append(run)
            by_folder[path] = run
        run = by_folder[path]
        run.update(
            name=info["run_id"],
            stage=info["stage_id"],
            commit=info["git_commit"],
            config=manifest["config_path"],
            snapshot=manifest["config"],
            data_overrides={},
        )
        run.setdefault("hardware", ", ".join(manifest["override_paths"]) or "recipe")
    return runs


def training_data(run: dict) -> dict | None:
    """The [data] section a run trained with: its config at the commit it ran, plus overrides."""
    if "config" not in run:
        return None
    raw = run.get("snapshot") or tomllib.loads(
        subprocess.run(
            ["git", "show", f"{run['commit']}:{run['config']}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
    )
    data = raw["data"] | run.get("data_overrides", {})
    return {
        "config": f"{run['config']}@{run['commit']}",
        "overrides": run.get("data_overrides", {}),
        "samples": data["epoch_size"] * data["num_epochs"],
        "epoch_size": data["epoch_size"],
        "num_epochs": data["num_epochs"],
        "global_batch": raw["train"]["global_batch_size"],
        "dev_size": data.get("dev_size"),
        "phases": data.get("phases", []),
        "sources": [
            {"name": s["name"], "task": s["task"], "share": s["share"]} for s in data["sources"]
        ],
    }


def at_step(history: list[dict], step: int) -> dict[str, float]:
    """Last logged training numbers up to `step`; dev loss only if evaluated at `step`."""
    values = {}
    for entry in history:
        if entry["step"] > step:
            break
        for key, name in CURVES.items():
            if key in entry and (key != "eval_loss" or entry["step"] == step):
                values[name] = float(entry[key])
    return values


def score_metrics(name: str, scores: dict) -> tuple[dict[str, float], dict[str, float]]:
    """`all` group as `<eval>/<metric>` (the headline), every other as `<eval>/<group>/<metric>`."""
    headline = flatten(scores.get("all", {}), f"{name}/")
    groups = flatten({k: v for k, v in scores.items() if k != "all"}, f"{name}/")
    return headline, groups


def percent(key: str, value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.0f}" if key == "n" else f"{100 * value:.1f}"


def eval_table(evals: dict[str, dict], reports: dict[str, dict]) -> str:
    if not evals:
        return "No eval report covers this checkpoint yet."
    rows = [
        "| eval | what | " + " | ".join(HEADLINE.values()) + " |",
        "|---|---|" + "---|" * len(HEADLINE),
    ]
    for name, scores in evals.items():
        cells = [percent(key, scores.get("all", {}).get(key)) for key in HEADLINE]
        rows.append(f"| {name} | {reports[name]['description']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def eval_data_note(names: list[str], reports: dict[str, dict]) -> str:
    lines = []
    for name in names:
        report, profile = reports[name], reports[name]["profile"]
        sources = ", ".join(
            f"{s} {n if n is not None else '?'}" for s, n in profile["sources"].items()
        )
        lines.append(
            f"- **{name}**: {profile['items']} items from the {profile['split']} split "
            f"(`{report['config']}`): {sources}"
        )
    return "\n".join(lines)


def training_data_note(data: dict | None, sources: bool) -> str:
    if data is None:
        return "No training data: not trained here."
    overrides = f", overrides {data['overrides']}" if data["overrides"] else ""
    head = (
        f"`{data['config']}`{overrides}: {data['samples']:,} samples "
        f"({data['epoch_size']:,} x {data['num_epochs']} epochs), global batch "
        f"{data['global_batch']}, dev set {data['dev_size']}, {len(data['sources'])} sources"
    )
    if not sources:
        return head + " (table in the training run's note)."
    rows = ["| source | task | share |", "|---|---|---|"]
    rows += [f"| {s['name']} | {s['task']} | {s['share']:.1%} |" for s in data["sources"]]
    return head + ".\n\n" + "\n".join(rows)


def dataset_input(name: str, source_type: str, source: str, profile: dict, context: str):
    from mlflow.entities import Dataset, DatasetInput, InputTag

    dataset = Dataset(name, digest(profile), source_type, source, profile=json.dumps(profile))
    return DatasetInput(dataset, tags=[InputTag("mlflow.data.context", context)])


def new_run(client, experiment_id: str, name: str, tags: dict, params: dict, datasets: list) -> str:
    from mlflow.entities import Param

    run_id = client.create_run(experiment_id, run_name=name, tags=tags).info.run_id
    client.log_batch(run_id, params=[Param(k, str(v)) for k, v in params.items() if v is not None])
    if datasets:
        client.log_inputs(run_id, datasets=datasets)
    return run_id


def new_model(
    client,
    experiment_id: str,
    name: str,
    run_id: str,
    tags: dict,
    params: dict,
    model_type: str = "LoRA adapter",
) -> str:
    """A logged model (a Models-tab row) that points at the run; its weights stay on disk."""
    model = client.create_logged_model(
        experiment_id,
        name=re.sub(r"[/:.%\"']", "-", name),  # characters MLflow refuses in model names
        source_run_id=run_id,
        tags=tags,
        params={k: str(v) for k, v in params.items() if v is not None},
        model_type=model_type,
    )
    client.finalize_logged_model(model.model_id, "READY")
    return model.model_id


def log_metrics(client, run_id: str, metrics: list[tuple]) -> None:
    """Metrics as (key, value, step[, model_id[, dataset name, dataset digest]]); ends the run.
    A later entry with the same key and step replaces an earlier one."""
    from mlflow.entities import Metric

    now = int(time.time() * 1000)
    unique = {(m[0], m[2]): m for m in metrics}
    items = [Metric(key, value, now, step, *scope) for key, value, step, *scope in unique.values()]
    for i in range(0, len(items), 1000):  # MLflow takes at most 1000 metrics per batch
        client.log_batch(run_id, metrics=items[i : i + 1000])
    client.set_terminated(run_id)


def pick_top(folders: list[Path], states: dict, rows: dict, n: int) -> list[Path]:
    """The n best checkpoints, best first: highest 1-NED in `rows` (the run's rank_by eval), then
    lowest dev loss; checkpoints with neither come last, newest first."""

    def key(folder: Path) -> tuple:
        ned = rows.get(label(folder), {}).get("all", {}).get("one_minus_ned")
        dev = at_step(states[folder].get("log_history", []), step_of(folder)).get("dev/loss")
        return (ned is None, -(ned or 0), dev is None, dev or 0, -step_of(folder))

    return sorted(folders, key=key)[:n]


def log_training_run(
    client,
    experiment_id: str,
    run: dict,
    reports: dict,
    top: int | None = None,
    keep: set[str] | None = None,
) -> set[str]:
    """Parent run plus a child run and a logged model per checkpoint (only the `top` best if set);
    returns the labels covered. Models-tab columns: training numbers and each eval's headline, or
    only the metric keys in `keep`; every other metric stays on the run."""

    def on_model(key: str, headline: bool) -> bool:
        return key in keep if keep is not None else headline

    folders = sorted(
        (
            Path(p)
            for p in glob.glob(run.get("checkpoints", ""))
            if Path(p, "adapter_config.json").is_file()
        ),
        key=step_of,
    )  # merged models have no adapter_config.json
    own = {label(f): step_of(f) for f in folders} | ({run["model"]: 0} if "model" in run else {})
    states = {f: read_json(f / "trainer_state.json") for f in folders}
    adapters = {f: read_json(f / "adapter_config.json") for f in folders}
    last_state = states[folders[-1]] if folders else {}
    last_adapter = adapters[folders[-1]] if folders else {}
    notes = {str(k): v for k, v in run.get("checkpoint_notes", {}).items()}
    tags = {"stage": run["stage"], "hardware": run["hardware"]}

    data = training_data(run)
    if data and last_state.get("max_steps"):
        steps = data["samples"] / data["global_batch"]
        if abs(steps - last_state["max_steps"]) > 1:
            log.warning(
                "%s: %s gives %.0f steps, the checkpoints planned %d: wrong commit or overrides?",
                run["name"],
                data["config"],
                steps,
                last_state["max_steps"],
            )
    train_inputs = (
        [dataset_input(f"{run['name']} training mix", "git", data["config"], data, "training")]
        if data
        else []
    )

    def eval_inputs(names) -> list:
        return [
            dataset_input(n, "local", reports[n]["config"], reports[n]["profile"], "evaluation")
            for n in names
        ]

    evals_of = {c: {n: r["rows"][c] for n, r in reports.items() if c in r["rows"]} for c in own}
    series, used = [], []
    for name, report in reports.items():
        steps = {own[c]: scores for c, scores in report["rows"].items() if c in own}
        if steps and report["start"] not in own and report["start"] in report["rows"]:
            steps[0] = report["rows"][report["start"]]
        for step, scores in steps.items():
            headline, groups = score_metrics(report["column"], scores)
            series += [(k, v, step) for k, v in (headline | groups).items()]
        used += [name] if steps else []
    curves = [
        (name, float(entry[key]), entry["step"])
        for entry in last_state.get("log_history", [])
        for key, name in CURVES.items()
        if key in entry
    ]

    table = ["| step | train loss | dev loss | evaluated by | note |", "|---|---|---|---|---|"]
    for folder in folders:
        step = step_of(folder)
        values = at_step(states[folder].get("log_history", []), step)
        cells = [round(values[k], 4) if k in values else "-" for k in ("train/loss", "dev/loss")]
        cells.append(", ".join(evals_of[label(folder)]))
        table.append(
            f"| {step} | " + " | ".join(str(c) for c in cells) + f" | {notes.get(str(step), '')} |"
        )
    sections = [run["notes"].strip(), "**Training data**", training_data_note(data, sources=True)]
    if folders:
        sections += ["**Checkpoints**", "\n".join(table)]
    if "model" in run:
        sections += ["**Evaluations**", eval_table(evals_of[run["model"]], reports)]
    sections += ["**Eval data**", eval_data_note(used, reports)] if used else []
    parent_params = {
        "stage": run["stage"],
        "hardware": run["hardware"],
        "model": run.get("model"),
        "checkpoints": run.get("checkpoints"),
        "num_checkpoints": len(folders),
        "training_config": data["config"] if data else None,
        "training_samples": data["samples"] if data else None,
        "global_batch": data["global_batch"] if data else None,
        "base_model": last_adapter.get("base_model_name_or_path"),
        "lora_r": last_adapter.get("r"),
        "lora_alpha": last_adapter.get("lora_alpha"),
        "lora_target_modules": last_adapter.get("target_modules"),
        "lora_rank_pattern": last_adapter.get("rank_pattern") or None,
        "max_steps": last_state.get("max_steps"),
        "micro_batch": last_state.get("train_batch_size"),
        "logging_steps": last_state.get("logging_steps"),
        "save_steps": last_state.get("save_steps"),
        "eval_steps": last_state.get("eval_steps"),
    }
    parent_tags = tags | {
        "kind": "training-run" if folders else "base-model",
        "mlflow.note.content": "\n\n".join(sections),
    }
    parent = new_run(
        client,
        experiment_id,
        run["name"],
        parent_tags,
        parent_params,
        train_inputs + eval_inputs(used),
    )
    metrics = curves + series
    if "model" in run:  # the base model is a Models-tab row too
        model_id = new_model(
            client, experiment_id, run["name"], parent, tags, {"model": run["model"]}
        )
        for name, scores in evals_of[run["model"]].items():
            column = reports[name]["column"]
            headline, groups = score_metrics(column, scores)
            scope = (model_id, column, reports[name]["digest"])
            metrics += [
                (k, v, 0, *scope)
                for k, v in (headline | groups).items()
                if on_model(k, k in headline)
            ]
    log_metrics(client, parent, metrics)
    log.info(
        "%s: %d checkpoints, %d curve points, %d eval points",
        run["name"],
        len(folders),
        len(curves),
        len(series),
    )

    ranked_by = run.get("rank_by")
    if ranked_by and ranked_by not in reports:
        raise ValueError(f"{run['name']}: rank_by {ranked_by!r} is not an eval report name")
    chosen = (
        pick_top(folders, states, reports[ranked_by]["rows"] if ranked_by else {}, top)
        if top
        else folders
    )
    for rank, folder in enumerate(chosen, 1):
        step, state, adapter = step_of(folder), states[folder], adapters[folder]
        evals = evals_of[label(folder)]
        values = at_step(state.get("log_history", []), step)
        max_steps = last_state.get("max_steps") or state.get("max_steps")
        resumable = (folder / "optimizer.pt").is_file()
        lines = [
            f"**{run['name']}**, checkpoint {step}"
            + (f" of {max_steps} planned steps ({step / max_steps:.0%})" if max_steps else ""),
            f"Folder: `{folder.as_posix()}` "
            + (
                "(full checkpoint: training can resume from it)"
                if resumable
                else "(adapter only: not resumable)"
            ),
            f"LoRA r{adapter.get('r')} / alpha {adapter.get('lora_alpha')} on "
            f"`{adapter.get('base_model_name_or_path')}` (path on the training machine). "
            f"Train loss {values.get('train/loss', '-')}, dev loss "
            f"{values.get('dev/loss', 'not evaluated at this step')}.",
        ]
        if top:
            by = f"{ranked_by} 1-NED, then dev loss" if ranked_by else "dev loss"
            lines.append(f"**Top {top}:** #{rank} of {len(folders)} checkpoints, ranked by {by}.")
        if step_note := notes.get(str(step)):
            lines.append(f"**Note:** {step_note}")
        lines += ["**Evaluations**", eval_table(evals, reports)]
        lines += ["**Eval data**", eval_data_note(list(evals), reports)] if evals else []
        lines += ["**Training data**", training_data_note(data, sources=False)]
        lines += ["**Training run**", run["notes"].strip()]
        params = {
            "stage": run["stage"],
            "hardware": run["hardware"],
            "training_run": run["name"],
            "folder": folder.as_posix(),
            "step": step,
            "resumable": resumable,
            "base_model": adapter.get("base_model_name_or_path"),
            "lora_r": adapter.get("r"),
            "lora_alpha": adapter.get("lora_alpha"),
            "training_config": data["config"] if data else None,
        }
        lineage = read_json(folder / "lineage.json")
        child_tags = tags | {
            **{k: str(v) for k, v in lineage.items() if v is not None},
            "kind": "checkpoint",
            "training_run": run["name"],
            "evaluated": str(bool(evals)).lower(),
            **({"rank": str(rank)} if top else {}),
            "mlflow.parentRunId": parent,
            "mlflow.note.content": "\n\n".join(lines),
        }
        name = f"{run['name']} · {step}"
        child = new_run(
            client, experiment_id, name, child_tags, params, train_inputs + eval_inputs(evals)
        )
        model_tags = tags | {"training_run": run["name"], "folder": folder.as_posix()}
        model_id = new_model(client, experiment_id, name, child, model_tags, params)
        adapter_mb = sum(p.stat().st_size for p in folder.glob("*.safetensors")) / 1e6
        metrics = [("step", step, step), ("adapter_mb", adapter_mb, step)]
        metrics += [
            (k, v, step, model_id) if on_model(k, True) else (k, v, step) for k, v in values.items()
        ]
        for eval_name, scores in evals.items():
            column = reports[eval_name]["column"]
            headline, groups = score_metrics(column, scores)
            scope = (model_id, column, reports[eval_name]["digest"])
            metrics += [
                (k, v, step, *scope) if on_model(k, k in headline) else (k, v, step)
                for k, v in (headline | groups).items()
            ]
        log_metrics(client, child, metrics)
    return set(own)


def clear(client, experiment_id: str) -> None:
    """Delete the experiment's runs and logged models (soft delete), so a re-run replaces them."""
    for old in client.search_runs([experiment_id], max_results=50000):
        client.delete_run(old.info.run_id)
    models, token = [], None
    while True:
        page = client.search_logged_models([experiment_id], page_token=token)
        models += page
        if not (token := page.token):
            break
    for model in models:
        client.delete_logged_model(model.model_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--top",
        type=int,
        help="only each run's N best checkpoints (by its rank_by eval), "
        "into the experiment '<experiment>-top<N>'",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    load_env()
    from mlflow import MlflowClient

    catalog = tomllib.loads(args.config.read_text(encoding="utf-8"))
    reports = read_reports(catalog["eval_configs"], catalog.get("aliases", {}))
    set_columns(reports, catalog.get("columns", {}))
    client = MlflowClient()
    experiment_name = catalog["experiment"] + (f"-top{args.top}" if args.top else "")
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    )
    catalog["runs"] = discover_runs(catalog["runs"], storage_path("outputs/runs"))
    clear(client, experiment_id)
    covered = set()
    keep = set(catalog["top_metrics"]) if args.top and "top_metrics" in catalog else None
    for run in catalog["runs"]:
        covered |= log_training_run(client, experiment_id, run, reports, args.top, keep)
    for name, report in reports.items():
        if missing := sorted(set(report["rows"]) - covered):
            log.warning("%s scored checkpoints the catalog does not list: %s", name, missing)
    log.info(
        "%d runs -> %s, experiment %s", len(catalog["runs"]), client.tracking_uri, experiment_name
    )


if __name__ == "__main__":
    main()

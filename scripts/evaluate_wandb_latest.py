"""Score top OCR adapters from every W&B training run on public test files, then golden regions."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import tracking
from dataEngine.storage import logical_path, storage_path, storage_root
from evaluation.shortlist import CATEGORIES, PUBLIC, cohort, prepare
from tracking.shortlist import INDEX, WEIGHTS, candidates, file_digest, select

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("outputs/wandb_checkpoints")
BASE = "deepseek-ai/DeepSeek-OCR-2"
LEGACY = tomllib.loads((ROOT / "configs/checkpoints.toml").read_text("utf8"))["legacy_parents"]
PRINTED = next(name for name, (parent, _) in LEGACY.items() if parent == BASE)
MODEL = tomllib.loads((ROOT / PUBLIC).read_text("utf8"))["model"] | {"name_or_path": BASE}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), "utf8")
    tmp.replace(path)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def runs(api, args):
    if args.run:
        for path in dict.fromkeys(args.run):
            yield api.run(path)
        return
    if not args.entity:
        raise SystemExit("Specify --entity or WANDB_ENTITY")
    projects = args.project or [p.name for p in api.projects(args.entity)]
    for project in dict.fromkeys(projects):
        for run in api.runs(f"{args.entity}/{project}"):
            if run.job_type not in ("eval", "evaluation"):
                yield run


def download(artifact):
    folder = storage_path(CACHE) / key(artifact.qualified_name)
    folder.mkdir(parents=True, exist_ok=True)
    files = ["adapter_config.json", WEIGHTS]
    if "lineage.json" in artifact.manifest.entries:
        files.append("lineage.json")
    for name in files:
        entry = artifact.get_entry(name)
        path = folder / name
        if not path.exists() or file_digest(path) != entry.digest:
            entry.download(root=str(folder))
        if file_digest(path) != entry.digest:
            raise ValueError(f"Digest mismatch for {artifact.qualified_name}/{name}")
    return folder


def ensure_base(name, available):
    if name == BASE:
        return
    if name not in LEGACY and (
        not name.startswith("outputs/runs/")
        or not name.endswith("/merged")
        or ".." in Path(name).parts
    ):
        raise ValueError(f"Unsupported adapter base: {name}")
    target = storage_path(name)
    if (target / "config.json").is_file() and any(target.glob("*.safetensors")):
        return
    if name not in LEGACY or LEGACY[name][1] not in available:
        raise FileNotFoundError(f"Copy the exact merged model to {target}; parent absent from scan")
    parent, digest = LEGACY[name]
    ensure_base(parent, available)
    folder = download(available[digest])
    from models.deepseek_ocr.loader import ModelConfig, load_model, load_tokenizer
    from training.__main__ import save_merged

    cfg = ModelConfig(**(MODEL | {"name_or_path": storage_path(parent).as_posix()}))
    print(f"Building {target} from {parent} and {folder}", flush=True)
    staging = target.with_name("merged.build")
    save_merged(load_model(cfg, folder), load_tokenizer(cfg), staging)
    staging.rename(target)


def discover(api, args, bundle):
    scores = json.loads(INDEX.read_text("utf8"))
    available, pending = {}, []
    for run in runs(api, args):
        path = f"{run.entity}/{run.project}/{run.id}"
        print(f"Inspecting {path}", flush=True)
        try:
            rows = candidates(run, storage_path(CACHE), scores)
        except Exception as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            bundle["errors"][path] = type(exc).__name__
            continue
        if not rows:
            bundle["skipped"].append(path)
            continue
        available.update({row["digest"]: artifact for row, artifact in rows})
        for row, artifact in select(rows, args.top):
            result = dict(row, run=path, run_name=run.name, scores={})
            bundle["results"].append(result)
            pending.append((result, artifact))
            print(f"  #{row['rank']} step {row['step']} ({row['selection']})")
    return available, pending


def evaluate(row, folder, suite, profile, items_path, nproc):
    from evaluation.__main__ import eval_dir

    model = row["model"]
    raw = dict(
        name=f"{suite}_{key([profile, model])}",
        model=model | {"name_or_path": storage_path(model["name_or_path"]).as_posix()},
        eval=dict(output_dir=str(storage_path(CACHE) / "references"), no_repeat_ngram_size=35),
    )
    checkpoint = str(storage_path(folder)) if folder else "start"
    out = eval_dir(checkpoint, raw, "test")
    job = out / "job.json"
    write(job, dict(raw=raw, checkpoint=checkpoint, items=str(items_path)))
    command = [sys.executable]
    if nproc > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}"]
    command += ["-m", "evaluation.shortlist", str(job)]
    env = os.environ | {"WANDB_API_KEY": "", "MLFLOW_TRACKING_URI": "", "WANDB_MODE": "disabled"}
    subprocess.run(command, check=True, env=env)
    scores = json.loads((out / "scores.json").read_text("utf8"))
    if scores["all"]["n"] != profile["n"]:
        raise ValueError(f"Wrong item count in {out}")
    for category, count in profile.get("categories", {}).items():
        lang, script = category.split("_")
        if scores[f"script={script}|lang={lang}"]["n"] != count:
            raise ValueError(f"Wrong {category} count in {out}")
    return scores


def references():
    for name, revision, infer in [
        (BASE, MODEL["revision"], None),
        ("deepseek-ai/DeepSeek-OCR", "9f30c71f441d010e5429c532364a86705536c53a", {}),
        (
            "baidu/Unlimited-OCR",
            "17613a82366d5139300f00cf8984aef90dbfe57f",
            {"prompt": "<image>document parsing."},
        ),
        (
            "baidu/Unlimited-OCR-2",
            "cb16b920ec2249c4b280f3aa67942e00b5099122",
            {"prompt": "<PAGE><image>Multi page parsing.", "strip": ["<PAGE>"]},
        ),
    ]:
        yield dict(
            run="reference",
            run_name=name,
            artifact=name,
            step=0,
            rank=0,
            scores={},
            model=MODEL | dict(name_or_path=name, revision=revision, infer=infer),
        )


def execute(api, args):
    bundle = dict(
        schema_version=2,
        top=args.top,
        datasets={},
        results=[],
        skipped=[],
        errors={},
        complete=False,
    )
    available, pending = discover(api, args, bundle)
    if not pending:
        raise SystemExit(
            "No usable OCR adapters found. Check W&B entity, projects and artifact access."
        )
    if args.baselines:
        for row in references():
            pending.append((row, None))
            bundle["results"].append(row)
    if args.plan:
        plan = args.output.with_suffix(".plan.json")
        write(plan, bundle)
        print(f"Selected {len(pending)} models. See {plan} for skipped runs and errors.")
        if bundle["errors"]:
            raise SystemExit("Discovery incomplete. Inspect the plan before starting evaluation.")
        return
    previous = json.loads(args.output.read_text("utf8")) if args.output.exists() else {}
    public = previous.get("datasets", {}).get("public")
    if public and public.get("categories") != dict.fromkeys(CATEGORIES, args.test_size):
        raise SystemExit("Public categories or sample size changed. Use a fresh --output.")
    old = {(r["run"], r["artifact"]): r for r in previous.get("results", [])}
    if previous and (
        previous.get("schema_version") != 2
        or not set(old).issubset({(r["run"], r["artifact"]) for r, _ in pending})
    ):
        raise SystemExit(
            "Selection changed. Use a different --output to preserve the previous run."
        )
    for row, artifact in pending:
        prior = old.get((row["run"], row["artifact"]))
        if (
            prior
            and prior.get("digest") == row.get("digest")
            and prior.get("model")
            and (
                prior["model"] == row["model"]
                if not artifact
                else prior["model"] == MODEL | {"name_or_path": prior["model"]["name_or_path"]}
            )
        ):
            row["model"] = prior["model"]
            row["scores"] = prior["scores"]
            if set(row["scores"]) == {"public", "golden"}:
                if "folder" in prior:
                    row["folder"] = prior["folder"]
                continue
        try:
            if artifact:
                folder = download(artifact)
                base = json.loads((folder / "adapter_config.json").read_text("utf8"))[
                    "base_model_name_or_path"
                ]
                base = logical_path(base)
                model = MODEL | {"name_or_path": base}
                if row.get("model") != model:
                    row["scores"] = {}
                row["model"] = model
                ensure_base(base, available)
                row["folder"] = logical_path(folder)
        except Exception as exc:
            bundle["errors"][row["artifact"]] = type(exc).__name__
            print(f"{row['artifact']}: {exc}", file=sys.stderr)
    bundle["datasets"] = previous.get("datasets", {})
    for suite in ("public", "golden"):
        if suite in bundle["datasets"] and all(suite in row["scores"] for row, _ in pending):
            continue
        if not args.skip_data_prep:
            prepare(suite, args.workers)
        items, profile = cohort(suite, args.test_size)
        if profile != bundle["datasets"].get(suite, profile):
            raise SystemExit("Dataset changed. Choose a fresh --output.")
        bundle["datasets"][suite] = profile
        items_path = storage_path(CACHE) / f"{suite}_{profile['digest']}.json"
        write(items_path, items)
        write(args.output, bundle)
        for row, _artifact in pending:
            if suite in row["scores"] or row["artifact"] in bundle["errors"]:
                continue
            print(f"{suite}: {row['artifact']}", flush=True)
            try:
                row["scores"][suite] = evaluate(
                    row, row.get("folder"), suite, profile, items_path, args.nproc
                )
            except Exception as exc:
                bundle["errors"][row["artifact"] + "/" + suite] = type(exc).__name__
                print(f"{row['artifact']}: {exc}", file=sys.stderr)
            write(args.output, bundle)
    bundle["complete"] = not bundle["errors"]
    write(args.output, bundle)
    if not bundle["complete"]:
        raise SystemExit(
            f"Partial results saved in {args.output}. Check errors and rerun to resume."
        )
    print(f"Saved {len(pending)} models to {args.output}")


def main():
    os.chdir(ROOT)
    tracking.load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=os.getenv("WANDB_ENTITY"))
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--project", action="append", help="Repeat to restrict projects (default all)"
    )
    scope.add_argument(
        "--run", action="append", help="Repeat entity/project/run-id to restrict runs"
    )
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--test-size",
        type=int,
        default=500,
        help="Files per language and writing type (default 500, total 2000)",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/eval/hi_en_4x500.json"))
    parser.add_argument("--skip-data-prep", action="store_true")
    parser.add_argument(
        "--baselines",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include both versions of DeepSeek-OCR and Unlimited-OCR (default on)",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Build and verify both samples from converted data without W&B or inference",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="List selections without downloading weights or evaluating",
    )
    parser.add_argument("--allow-test-split", action="store_true")
    args = parser.parse_args()
    if not args.plan and not args.allow_test_split:
        parser.error(
            "This shortlist uses locked test data. Pass --allow-test-split for milestones."
        )
    args.output = storage_path(args.output)
    if storage_root():
        print(f"Storage directory {storage_root()}, bundle {args.output}", flush=True)
    if min(args.top, args.test_size, args.workers, args.nproc) < 1:
        parser.error("Counts must be positive")
    if args.check_data:
        for suite in ("public", "golden"):
            _, profile = cohort(suite, args.test_size)
            print(suite, json.dumps(profile, indent=2))
        return
    import wandb

    execute(wandb.Api(), args)


if __name__ == "__main__":
    main()

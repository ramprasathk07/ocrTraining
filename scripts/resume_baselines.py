"""Complete missing reference scores from a local HF cache, without W&B or downloads."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import tracking
from dataEngine.storage import logical_path, storage_path, storage_root
from scripts.evaluate_wandb_latest import CACHE, ROOT, evaluate, references, write


def find_cache(model, roots):
    """Use only the pinned revision, even if another version is available locally."""
    directory = "models--" + model["name_or_path"].replace("/", "--")
    for root in roots:
        folder = root / directory / "snapshots" / model["revision"]
        required = {"tokenizer_config.json", "tokenizer.json", "config.json"}
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            required.update(json.loads(index.read_text("utf8"))["weight_map"].values())
        else:
            required.add("model.safetensors")
        if all((folder / name).is_file() for name in required):
            cfg = json.loads((folder / "config.json").read_text("utf8"))
            module = cfg["auto_map"]["AutoModel"].split(".")[0]
            if (folder / f"{module}.py").is_file():
                return root
    return None


def saved_items(suite, profile):
    path = storage_path(CACHE) / f"{suite}_{profile['digest']}.json"
    items = json.loads(path.read_text("utf8"))
    digest = hashlib.sha256()
    for item in items:
        image = Path(item["image"])
        portable = item | {"image": str(Path(logical_path(image)))}
        digest.update(json.dumps(portable, sort_keys=True).encode())
        digest.update(image.read_bytes())
    if len(items) != profile["n"] or digest.hexdigest() != profile["digest"]:
        raise ValueError(f"Saved {suite} inputs differ from the original evaluation")
    return path


def resume(bundle, output, roots, check):
    refs = {r["artifact"]: r for r in references()}
    jobs = []
    missing = []
    for row in bundle["results"]:
        name = row["artifact"]
        pending = [s for s in ("public", "golden") if s not in row["scores"]]
        if not pending:
            continue
        if name not in refs or row["model"] != refs[name]["model"]:
            raise ValueError(f"Unexpected pending model or revision: {name}")
        cache = find_cache(refs[name]["model"], roots)
        print(f"{name}: {cache or 'missing pinned snapshot or weights'} ({', '.join(pending)})")
        if cache is None:
            missing.append(name)
        else:
            jobs.extend((row, suite, cache) for suite in pending)

    paths = {s: saved_items(s, bundle["datasets"][s]) for s in {job[1] for job in jobs}}
    if check:
        print(f"{len(jobs)} model/suite pairs ready, {len(missing)} models missing")
        return
    for row, suite, cache in jobs:
        name = row["artifact"]
        print(f"Evaluating {name} on {suite}", flush=True)
        # Each worker imports transformers in a fresh process.
        for variable in ("TRANSFORMERS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            os.environ[variable] = str(cache)
        try:
            result = evaluate(row, None, suite, bundle["datasets"][suite], paths[suite], 1)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            print(f"Failed {name}/{suite}: {exc}", flush=True)
            bundle["errors"][f"{name}/{suite}"] = type(exc).__name__
        else:
            row["scores"][suite] = result
            bundle["errors"].pop(f"{name}/{suite}", None)
        bundle["complete"] = not bundle["errors"] and all(
            set(r["scores"]) == {"public", "golden"} for r in bundle["results"]
        )
        write(output, bundle)
    if not bundle["complete"]:
        raise SystemExit("Still incomplete. Supply missing snapshots or check the worker errors.")
    print(f"All {len(bundle['results'])} models complete. Results: {output}")


def main():
    os.chdir(ROOT)
    tracking.load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=Path("outputs/eval/hi_en_pc_only_4x500.json")
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = storage_path(args.bundle)
    output = path.with_suffix(".offline.json")
    source = output if output.exists() else path
    print(f"Reading {source}")
    bundle = json.loads(source.read_text("utf8"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    home = Path.home() / ".cache/huggingface"
    roots = [(storage_root() or ROOT) / "huggingface/hub", home / "hub"]
    for var in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"):
        if os.environ.get(var):
            root = Path(os.environ[var]).expanduser()
            roots.append(root / "hub" if var == "HF_HOME" else root)
    resume(bundle, output, roots, args.check)


if __name__ == "__main__":
    main()

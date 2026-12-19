"""Content identities shared by training, evaluation and the model registry."""

import hashlib
import json
import subprocess
from pathlib import Path

from dataEngine.storage import logical_path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def portable(value):
    """Storage-root-relative paths, so hashes and lineage survive a move to another mount."""
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    return logical_path(value) if isinstance(value, str) else value


# Speed, memory and logging settings: --resume may change these, never the recipe.
RUNTIME_KEYS = {
    "model": ("attn_implementation",),
    "train": (
        "per_device_batch_size",
        "gradient_checkpointing",
        "logging_steps",
        "eval_steps",
        "save_steps",
    ),
    "data": ("num_workers",),
}


def recipe_digest(raw):
    """Config digest without RUNTIME_KEYS: the settings that decide the trained weights."""
    recipe = {key: dict(value) if isinstance(value, dict) else value for key, value in raw.items()}
    for section, keys in RUNTIME_KEYS.items():
        for key in keys:
            recipe.get(section, {}).pop(key, None)
    return digest(portable(recipe))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weights(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*.safetensors")) or sorted(folder.glob("*.bin"))
    if not files:
        return None
    if len(files) == 1:
        return sha256(files[0])
    return digest({p.name: sha256(p) for p in files})


def git_state():
    def git(*args):
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.rstrip()

    try:
        files = git("status", "--porcelain").splitlines()
        return dict(
            commit=git("rev-parse", "HEAD"),
            branch=git("branch", "--show-current"),
            dirty=bool(files),
            dirty_files=files,
        )
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, branch=None, dirty=True, dirty_files=["Git state unavailable"])


def require_clean(state, allow_dirty):
    if state["dirty"] and not allow_dirty:
        raise SystemExit("Dirty or unavailable Git tree. Commit changes or use --allow-dirty.")


def read_lineage(folder):
    path = Path(folder) / "lineage.json"
    return json.loads(path.read_text("utf8")) if path.is_file() else {}


def provenance(cfg, path, overrides, state):
    files = {}
    for source in cfg.data.sources:
        records = [source.path] if source.path.is_file() else sorted(source.path.glob("*.jsonl"))
        if source.splits:
            records.extend(sorted(source.splits.glob("*.txt")))
        files[source.name] = {p.name: sha256(p) for p in records}
    folder = Path(cfg.model.name_or_path)
    parent = read_lineage(folder)
    model = {"path": logical_path(cfg.model.name_or_path)}
    if folder.is_dir():
        model.update(
            sha256=weights(folder),
            adapter_sha256=parent.get("adapter_sha256"),
            lineage_sha256=digest(parent) if parent else None,
        )
        if parent and parent.get("sha256") != model["sha256"]:
            raise ValueError("Parent weights do not match lineage")
    else:
        model["hf_revision"] = cfg.model.revision
    private = (
        cfg.stage.id not in {"1A", "1B", "1M"}
        or parent.get("privacy_tier") == "private_golden"
        or any("golden" in (s.name + str(s.path)).lower() for s in cfg.data.sources)
    )
    restrictions = set(parent.get("restrictions", []))
    if any(s.name.startswith("nayana_") for s in cfg.data.sources):
        restrictions.add(
            "NayanaOCR 2025: CC BY-NC 4.0 with supplemental terms, attribution required"
        )
    return dict(
        restrictions=sorted(restrictions),
        run_id=cfg.name,
        config_path=Path(path).as_posix(),
        override_paths=[Path(o).as_posix() for o in overrides],
        git=state,
        resolved_config_sha256=digest(portable(cfg.raw)),
        parent_model=model,
        dataset_fingerprint=digest(files),
        source_hashes=files,
        privacy_tier="private_golden" if private else "public",
    )


def stamp(folder, manifest, step, adapter_hash=None, wandb_url=None):
    checksum = weights(folder)
    if not checksum:
        raise ValueError(f"No weights in {folder}")
    parent = manifest["parent_model"]
    info = {
        key: manifest[key]
        for key in ("run_id", "resolved_config_sha256", "dataset_fingerprint", "privacy_tier")
    }
    info.update(
        restrictions=manifest.get("restrictions", []),
        schema_version=1,
        stage_id=manifest["stage"]["id"],
        step=step,
        git_commit=manifest["git"]["commit"],
        git_dirty=manifest["git"]["dirty"],
        parent_model=parent["path"],
        parent_adapter_sha256=parent.get("adapter_sha256"),
        parent_sha256=parent.get("sha256"),
        hf_revision=parent.get("hf_revision"),
        sha256=checksum,
        adapter_sha256=adapter_hash or checksum,
        wandb_run_url=wandb_url,
    )
    for name, value in [("run_manifest", manifest), ("lineage", info)]:
        dest = folder / f"{name}.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf8"
        )
        tmp.replace(dest)
    return info

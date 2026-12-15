"""Match local dev reports to W&B adapters by content, even across resumed runs."""

import base64
import hashlib
import json
import math
import re
import tomllib
from pathlib import Path

from tracking.catalog import label, read_reports

WEIGHTS = "adapter_model.safetensors"
INDEX = Path("configs/eval/adapter_scores.json")


def file_digest(path):
    # W&B manifest entries use base64 MD5 for uploaded files.
    with path.open("rb") as stream:
        return base64.b64encode(hashlib.file_digest(stream, "md5").digest()).decode()


def export_scores():
    catalog = tomllib.loads(Path("configs/checkpoints.toml").read_text("utf8"))
    reports = read_reports(catalog["eval_configs"], catalog.get("aliases", {}))
    scores = {}
    for run in catalog["runs"]:
        if key := run.get("rank_by"):
            for folder in Path(".").glob(run["checkpoints"]):
                path = folder / WEIGHTS
                row = reports[key]["rows"].get(label(folder))
                if path.is_file() and row:
                    scores[file_digest(path)] = dict(
                        rank_by=key, one_minus_ned=row["all"]["one_minus_ned"]
                    )
    if not scores:
        raise SystemExit("No local dev reports matched adapter files")
    INDEX.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", "utf8")
    print(f"Indexed {len(scores)} scored adapters in {INDEX}")


def step_of(artifact):
    meta = artifact.metadata or {}
    for key in ("train/global_step", "global_step", "checkpoint_step", "step"):
        value = meta.get(key)
        if isinstance(value, int | float) and math.isfinite(value) and int(value) == value:
            return int(value)
        if str(value).isdigit():
            return int(value)
    for name in [*artifact.aliases, artifact.name]:
        if match := re.search(r"checkpoint(?:_global_step)?[-_](\d+)(?:$|[:/])", name):
            return int(match[1])
    return None


def candidates(run, root, scores):
    """Read only manifests and trainer states before choosing which weights to download."""
    found = {}
    for artifact in run.logged_artifacts():
        if artifact.type != "model":
            continue
        entries = artifact.manifest.entries
        if WEIGHTS not in entries or "adapter_config.json" not in entries:
            continue
        digest = entries[WEIGHTS].digest
        meta = artifact.metadata or {}
        final = bool(meta.get("final_model") or "final_model" in artifact.aliases)
        step = step_of(artifact)
        state = {}
        if "trainer_state.json" in entries:
            folder = root / hashlib.sha256(artifact.qualified_name.encode()).hexdigest()
            path = artifact.get_entry("trainer_state.json").download(root=str(folder))
            state = json.loads(Path(path).read_text("utf8"))
            step = state.get("global_step", step)
        loss = next(
            (
                r["eval_loss"]
                for r in reversed(state.get("log_history", []))
                if r.get("step") == step and "eval_loss" in r
            ),
            None,
        )
        if loss is not None and not math.isfinite(loss):
            loss = None
        row = dict(
            artifact=artifact.qualified_name,
            digest=digest,
            step=step,
            dev_loss=loss,
            final=final,
            **scores.get(digest, {}),
        )
        if digest not in found or found[digest][0]["final"]:
            found[digest] = (row, artifact)
    if any(row["dev_loss"] is None for row, _ in found.values()):
        # W&B summary eval/loss may be stale between evaluation steps.
        losses = {
            r["train/global_step"]: r["eval/loss"]
            for r in run.scan_history(keys=["train/global_step", "eval/loss"])
            if isinstance(r.get("eval/loss"), int | float) and math.isfinite(r["eval/loss"])
        }
        for row, _ in found.values():
            if row["dev_loss"] is None:
                row["dev_loss"] = losses.get(row["step"])
    return list(found.values())


def select(rows, count):
    def key(pair):
        row = pair[0]
        score, loss = row.get("one_minus_ned"), row["dev_loss"]
        return (
            score is None,
            -(score or 0),
            loss is None,
            loss or 0,
            -(row["step"] or 0),
            row["artifact"],
        )

    selected = []
    seen = set()
    for row, artifact in sorted(rows, key=key):
        if row["step"] is not None and row["step"] in seen:
            continue
        seen.add(row["step"])
        reason = row.get("rank_by") or ("dev_loss" if row["dev_loss"] is not None else "unscored")
        selected.append((dict(row, rank=len(selected) + 1, selection=reason), artifact))
        if len(selected) == count:
            break
    return selected


if __name__ == "__main__":
    export_scores()

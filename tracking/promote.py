"""Register the exact evaluated weights by disk URI and move an MLflow alias."""

import argparse
import json
from pathlib import Path

from dataEngine.storage import storage_path
from tracking import load_env
from tracking.lineage import read_lineage, sha256, weights


def verify(folder, report, force=False, reason=None):
    info = read_lineage(folder)
    actual = weights(folder)
    if not actual or info.get("sha256") != actual:
        raise ValueError("Missing or mismatched lineage")
    hashes = report["checkpoint_sha256"]
    gates = report["gates"]
    # For comparisons only after-checkpoints have gate rows.
    if len(gates) != max(1, len(hashes) - 1) or hashes[-len(gates) :].count(actual) != 1:
        raise ValueError("Checkpoint is not a unique evaluated candidate")
    row = gates[hashes[-len(gates) :].index(actual)]
    if force and not (reason or "").strip():
        raise ValueError("--force requires --reason")
    if not force and (
        report.get("skipped") or not row or any(g.get("status") != "pass" for g in row)
    ):
        raise ValueError("Missing, skipped or failed gates")
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reason")
    args = parser.parse_args(argv)
    folder = storage_path(args.checkpoint).resolve()
    report = storage_path(args.report)
    info = verify(folder, json.loads(report.read_text("utf8")), args.force, args.reason)
    tags = {k: str(v) for k, v in info.items() if v is not None}
    tags.update(stage=info["stage_id"], disk_path=str(folder), report_sha256=sha256(report))
    if args.force:
        tags["force_reason"] = args.reason
    load_env()
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    try:
        client.create_registered_model(args.model_name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    version = client.create_model_version(args.model_name, folder.as_uri(), tags=tags)
    client.set_registered_model_alias(args.model_name, args.alias, version.version)
    print(args.model_name, args.alias, version.version)


if __name__ == "__main__":
    main()

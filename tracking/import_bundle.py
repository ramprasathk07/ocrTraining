"""Import server scores into a separate MLflow experiment, without deleting catalog entries."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from tracking import load_env
from tracking.catalog import log_metrics, new_model, new_run, score_metrics


def validate(bundle, partial):
    if bundle.get("schema_version") != 2 or not bundle.get("results"):
        raise ValueError("Expected a nonempty version 2 evaluation bundle")
    if not partial and (not bundle["complete"] or bundle["errors"]):
        raise ValueError("Incomplete evaluation. Resume on the server or specify --partial.")
    for row in bundle["results"]:
        if not partial and set(row["scores"]) != {"public", "golden"}:
            raise ValueError(f"Missing suites for {row['artifact']}")
        for suite, scores in row["scores"].items():
            if scores["all"]["n"] != bundle["datasets"][suite]["n"]:
                raise ValueError(f"Wrong sample count for {row['artifact']} on {suite}")


def populate(client, bundle, experiment, partial=False):
    validate(bundle, partial)
    existing = client.get_experiment_by_name(experiment)
    eid = existing.experiment_id if existing else client.create_experiment(experiment)
    added = 0
    for row in bundle["results"]:
        if not row["scores"]:
            continue
        record = {"result": row, "datasets": bundle["datasets"]}
        uid = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        if client.search_runs(
            [eid],
            filter_string=f"tags.bundle_key = '{uid}' AND attributes.status = 'FINISHED'",
            max_results=1,
        ):
            continue
        reference = row["run"] == "reference"
        name = row["run_name"]
        if not reference:
            name = f"{row['run'].split('/')[-1]} / {row.get('step') or row['artifact']}"
        tags = {
            "bundle_key": uid,
            "wandb_run": row["run"],
            "artifact": row["artifact"],
            "rank": str(row["rank"]),
            "coverage": ",".join(sorted(row["scores"])),
        }
        params = {
            k: row.get(k) for k in ("step", "selection", "dev_loss", "one_minus_ned", "digest")
        }
        params["base"] = row["model"]["name_or_path"]
        run_id = new_run(client, eid, name, tags, params, [])
        try:
            model_id = new_model(
                client,
                eid,
                name,
                run_id,
                tags,
                params,
                model_type="Base model" if reference else "LoRA adapter",
            )
            metrics = []
            for suite, scores in row["scores"].items():
                profile = bundle["datasets"][suite]
                headline, groups = score_metrics(f"{suite}/test", scores)
                metrics.extend(
                    (k, v, row.get("step") or 0, model_id, suite, profile["digest"][:32])
                    for k, v in (headline | groups).items()
                )
            client.log_dict(run_id, record, "scores.json")
            log_metrics(client, run_id, metrics)
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        added += 1
    return added


def main():
    # MLflow prints emoji before it marks HTTP runs finished, even on legacy Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--experiment", default="wandb-top5-eval")
    parser.add_argument("--tracking-uri", help="Defaults to MLFLOW_TRACKING_URI from .env")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    load_env()
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=args.tracking_uri)
    added = populate(
        client, json.loads(args.bundle.read_text("utf8")), args.experiment, args.partial
    )
    print(f"Imported {added} new results into {args.experiment}")


if __name__ == "__main__":
    main()

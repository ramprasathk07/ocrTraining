"""Before/after evaluation. The same command runs on 1 or N GPUs:

    torchrun --nproc_per_node=N -m evaluation --config configs/eval/test_data.toml \
        --split test --allow-test-split \\
        --checkpoint start [--checkpoint outputs/runs/stage1a_printed/merged ...]

`start` is the config's starting model ([model].name_or_path). A folder with
adapter_config.json loads as start model + LoRA; any other folder, or a hub id such as
deepseek-ai/DeepSeek-OCR-2 (at [model].revision), loads as a full model.
The first --checkpoint is "before"; every later one is compared with it.

Each [[eval.sources]] gives its task, sample size (`limit`), token limit and, optionally,
its own [image] mode. Crop tasks read a crop-record folder; page tasks read pages.jsonl,
the split files and the image root. Items are a fixed, seeded sample, sharded across ranks.
Per checkpoint: predictions.jsonl + scores.json (reused while nothing changed).
Rank 0 writes [eval].report_dir/report_<split>.md and .json, with gates. Predictions (raw
private text) stay under [eval].output_dir; the report holds scores only, plus examples when
comparing checkpoints. With W&B / MLflow keys in .env, each checkpoint's scores and gates
(not predictions or examples) are also logged as one tracker run (tracking/__init__.py).
"""

import argparse
import json
import logging
import random
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from accelerate import PartialState
from accelerate.utils import gather_object
from tqdm import tqdm

import tracking
from dataEngine.storage import read_config, storage_path
from dataEngine.tasks import get_task, page_blocks, read_split
from evaluation.metrics import cer
from evaluation.prompts import drift_warnings, prompts_used, record_run
from evaluation.report import (
    biggest_changes,
    bootstrap_cer,
    canaries,
    check_gate,
    markdown_report,
    score,
    validate_gates,
)
from models.deepseek_ocr.generate import generate_text
from models.deepseek_ocr.inputs import ImageConfig
from models.deepseek_ocr.loader import ModelConfig, load_model, load_tokenizer
from models.deepseek_ocr.reference import generate_reference
from tracking.lineage import digest, git_state, read_lineage, sha256, weights
from training.validation import SOURCE_KEYS

log = logging.getLogger("evaluation")
START = "start"


def select_items(raw: dict, split: str) -> tuple[list[dict], list[str]]:
    """Seeded sample per eval source; sources without records yet are skipped and named."""
    settings, items, skipped = raw["eval"], [], []
    for source in settings["sources"]:
        if unknown := set(source) - SOURCE_KEYS:
            raise ValueError(f"eval source {source.get('name')}: unknown keys {sorted(unknown)}")
        task = get_task(source["task"])
        splits = Path(source["splits"]) if "splits" in source else None
        records = read_split(task, Path(source["path"]), split, splits)
        if records is None:
            skipped.append(source["name"])
            continue
        root = Path(source["root"] if task.records == "pages" else source["path"])
        image_cfg = source.get("image", raw["image"])
        ImageConfig(**image_cfg)  # fail early on an unsupported mode
        random.Random(settings["seed"]).shuffle(records)
        for record in records[: source["limit"]]:
            sample = task(record, root)
            pages = task.records == "pages"
            item = {
                "id": record.id,
                "source": source["name"],
                "task": source["task"],
                "script": "page" if pages else record.script,
                "langs": sorted(record.langs),
                "prompt": sample.prompt,
                "image": str(sample.image),
                "target": sample.target,
                "image_cfg": image_cfg,
                "max_new_tokens": source["max_new_tokens"],
            }
            if sample.text_boxes:
                item["text_boxes"] = sample.text_boxes
            if pages:
                item["writer_group"] = digest(record.group_key)
                item["blocks"] = [
                    {"label": b.label, "box": list(b.box), "text": b.text}
                    for b in page_blocks(record)
                ]
            items.append(item)
    return items, skipped


def eval_dir(checkpoint: str, raw: dict, split: str) -> Path:
    """Local checkpoints keep their results inside, one folder per eval config (two configs on
    one checkpoint would otherwise overwrite each other); `start` and hub ids go under the run."""
    if checkpoint != START and Path(checkpoint).is_dir():
        return Path(checkpoint) / "eval" / raw["name"] / split
    return Path(raw["eval"]["output_dir"]) / checkpoint.replace("/", "__") / split


def label(checkpoint: str) -> str:
    return checkpoint if checkpoint == START else "/".join(Path(checkpoint).parts[-2:])


def item_hash(items):
    return digest(
        [
            {**item, "image": sha256(Path(item["image"])) if "image" in item else None}
            for item in items
        ]
    )


GATE_EXIT = 3  # argparse already uses 2 for usage errors


def model_for(raw, checkpoint):
    model = raw["model"]
    if checkpoint == START:
        return model
    if not _is_adapter(checkpoint):
        return model | {"name_or_path": checkpoint}
    info = read_lineage(checkpoint)
    if info:
        parent = storage_path(info["parent_model"]).as_posix()
        return model | {
            "name_or_path": parent,
            "revision": info.get("hf_revision") or model["revision"],
        }
    return model


def fingerprint(items: list[dict], raw: dict, checkpoint: str) -> str:
    """Full content hashes, independent of timestamps and local checkpoint locations."""
    model = model_for(raw, checkpoint).copy()
    parent = model.pop("name_or_path")
    base = weights(parent)
    info = read_lineage(checkpoint) if checkpoint != START else {}
    if _is_adapter(checkpoint) and info.get("parent_sha256") and base != info["parent_sha256"]:
        raise ValueError("Wrong adapter parent")
    adapter = Path(checkpoint) / "adapter_config.json"
    return digest(
        [
            item_hash(items),
            model,
            base or parent,
            weights(checkpoint) if adapter.is_file() else None,
            sha256(adapter) if adapter.is_file() else None,
            raw["eval"]["no_repeat_ngram_size"],
        ]
    )


def _is_adapter(checkpoint: str) -> bool:
    return (Path(checkpoint) / "adapter_config.json").is_file()


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_checkpoint(checkpoint: str, items: list[dict], raw: dict, split: str, state) -> list[dict]:
    """Predictions for every item, from cache when the fingerprint still matches."""
    out_dir, key = eval_dir(checkpoint, raw, split), fingerprint(items, raw, checkpoint)
    if (out_dir / "fingerprint.txt").is_file() and (out_dir / "fingerprint.txt").read_text() == key:
        log.info("%s: reusing predictions in %s", label(checkpoint), out_dir)
        return _read_jsonl(out_dir / "predictions.jsonl")

    model_cfg = ModelConfig(**model_for(raw, checkpoint))
    adapter = None
    if checkpoint != START:
        if _is_adapter(checkpoint):
            adapter = Path(checkpoint)
        else:
            model_cfg = replace(model_cfg, name_or_path=checkpoint)
    tokenizer = load_tokenizer(model_cfg)
    model = load_model(model_cfg, adapter).to(state.device).eval()
    generate = (
        generate_text
        if model_cfg.infer is None
        else partial(generate_reference, infer=model_cfg.infer)
    )
    no_repeat = raw["eval"]["no_repeat_ngram_size"]
    predictions = []
    totals: dict[str, list[float]] = {}  # source -> [edits, reference characters]: live CER only
    desc = label(checkpoint)
    if state.num_processes > 1:
        desc += f" (rank 0 of {state.num_processes})"
    with state.split_between_processes(items) as shard:
        bar = tqdm(
            shard, desc=desc, unit="item", dynamic_ncols=True, disable=not state.is_main_process
        )
        for item in bar:
            item_start = time.perf_counter()
            if "text_boxes" in item and model_cfg.infer is not None:
                raise ValueError("Reference backend does not support partially labeled pages")
            text, finished = generate(
                model,
                tokenizer,
                item["prompt"],
                Path(item["image"]),
                ImageConfig(**item["image_cfg"]),
                item["max_new_tokens"],
                no_repeat,
                **({"text_boxes": item["text_boxes"]} if "text_boxes" in item else {}),
            )
            seconds = time.perf_counter() - item_start
            predictions.append(
                {**item, "prediction": text, "finished": finished, "seconds": seconds}
            )
            source = totals.setdefault(item["source"], [0.0, 0])
            if item["target"]:  # cer() is undefined for an empty reference
                source[0] += cer([(item["target"], text)]) * len(item["target"])
                source[1] += len(item["target"])
            live = f"CER {source[0] / source[1]:.1%}" if source[1] else "CER -"
            bar.set_postfix_str(f"{item['source']} {live} | {seconds:.1f} s/item")
    predictions = gather_object(predictions)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if state.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in predictions)
        (out_dir / "scores.json").write_text(json.dumps(score(predictions), indent=2), "utf-8")
        (out_dir / "fingerprint.txt").write_text(key, encoding="utf-8")
    state.wait_for_everyone()
    return predictions


def write_report(
    raw: dict,
    split: str,
    checkpoints: list[str],
    predictions: list[list[dict]],
    skipped: list[str],
    bootstrap=0,
    fail_on_gate=False,
) -> Path:
    """Scores, gates and biggest changes for all checkpoints → report_<split>.md/.json."""
    gates = raw["eval"].get("gates", [])
    labels = [label(c) for c in checkpoints]
    scores = [score(p) for p in predictions]
    afters = scores[1:] or scores  # a single checkpoint can still meet value gates
    gate_results = [
        [check_gate(g, scores[0] if scores[1:] else {}, s) for g in gates] for s in afters
    ]
    changes = [biggest_changes(predictions[0], p) for p in predictions[1:]]
    used_sources = [s for s in raw["eval"]["sources"] if s["name"] not in skipped]
    prompts = prompts_used(used_sources)
    paths = [raw["model"]["name_or_path"] if c == START else c for c in checkpoints]
    warnings = drift_warnings(paths, prompts)
    out_dir = Path(raw["eval"]["report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"Evaluation: {raw['name']} ({split}, {len(predictions[0])} items)"
    report = markdown_report(
        title, labels, scores, gate_results, changes, skipped, prompts, warnings
    )
    names = raw["eval"].get(
        "canaries",
        [
            s["name"]
            for s in raw.get("data", {}).get("sources", [])
            if not s["name"].startswith("golden")
        ],
    )
    checks = canaries(scores, names)
    intervals = (
        [bootstrap_cer(p, bootstrap, raw["eval"]["seed"]) for p in predictions] if bootstrap else []
    )
    if checks:
        report += "\n## Forgetting canaries (CER change from baseline)\n"
        for source, entry in checks.items():
            report += (
                f"- {source} "
                + ", ".join("n/a" if x is None else f"{x:+.2%}" for x in entry["delta"])
                + "\n"
            )
    if intervals:
        report += "\n## Bootstrap 95% CER intervals\n"
        for name, results in zip(labels, intervals, strict=True):
            for source, entry in results.items():
                low, high = entry["ci95"]
                report += f"- {name} / {source} {low:.2%} to {high:.2%} ({entry['unit']})\n"
    state = git_state()
    (out_dir / f"report_{split}.md").write_text(report, encoding="utf-8")
    summary = {
        "checkpoints": labels,
        "split": split,
        "git_commit": state["commit"],
        "git_dirty": state["dirty"],
        "eval_config_sha256": digest(raw),
        "dataset_fingerprint": item_hash(
            [
                {k: v for k, v in p.items() if k not in {"prediction", "finished", "seconds"}}
                for p in predictions[0]
            ]
        ),
        "checkpoint_lineage": [read_lineage(c) for c in paths],
        "checkpoint_sha256": [weights(c) for c in paths],
        "canaries": checks,
        "bootstrap_rounds": bootstrap,
        "cer_intervals": intervals,
        "prompts": prompts,
        "prompt_warnings": warnings,
        "scores": scores,
        "gates": gate_results,
        "skipped": skipped,
    }
    (out_dir / f"report_{split}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    record_run(Path(raw["eval"]["prompts_dir"]), raw, split, labels, scores, prompts)
    # last: local records are complete even if a tracker is unreachable
    tracking.log_eval(
        raw, split, labels, paths, scores, gate_results, out_dir / f"report_{split}.json"
    )
    for warning in warnings:
        log.warning("prompt mismatch: %s", warning)
    failed = sum(g["status"].startswith("fail") for row in gate_results for g in row)
    log.info("report -> %s (%d gate(s) failed)", out_dir / f"report_{split}.md", failed)
    if fail_on_gate and (
        skipped or not gates or any(g["status"] != "pass" for row in gate_results for g in row)
    ):
        raise SystemExit(GATE_EXIT)
    return out_dir / f"report_{split}.md"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m evaluation")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        help=f"'{START}', a checkpoint folder or a hub id; repeat it, the first is the 'before'",
    )
    parser.add_argument(
        "--split", choices=["dev", "test"], default="dev", help="test only for reports"
    )
    parser.add_argument("--override", type=Path, action="append", default=[])
    parser.add_argument("--allow-test-split", action="store_true")
    parser.add_argument("--fail-on-gate", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test_split:
        parser.error("Test is reserved for milestones. Use --allow-test-split")
    if args.bootstrap < 0:
        parser.error("Negative bootstrap rounds")
    tracking.load_env()
    state = PartialState()
    logging.basicConfig(level=logging.INFO if state.is_main_process else logging.WARNING)
    raw = read_config(args.config, args.override) if args.override else read_config(args.config)
    if raw["eval"].get("split", args.split) != args.split:
        parser.error("Wrong split for this suite")
    validate_gates(raw["eval"].get("gates", []))
    checkpoints = [storage_path(c).as_posix() for c in args.checkpoint or [START]]

    items, skipped = select_items(raw, args.split)
    if not items:
        raise SystemExit("no evaluation items: convert at least one [[eval.sources]] first")
    predictions = [run_checkpoint(c, items, raw, args.split, state) for c in checkpoints]
    if state.is_main_process:
        write_report(
            raw, args.split, checkpoints, predictions, skipped, args.bootstrap, args.fail_on_gate
        )


if __name__ == "__main__":
    main()

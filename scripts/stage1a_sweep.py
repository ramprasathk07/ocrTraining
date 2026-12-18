"""Single-GPU Stage 1A sweep. From repo root: python -m scripts.stage1a_sweep --help"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

METHODS = ("rank", "wide", "selective", "full")
PROJECT = "hindi-ocr-printed-1a-sweep-20261217"
NAMES = dict(
    zip(METHODS, ("01-lora-r32", "02-lora-wide", "03-vision-projector", "04-full"), strict=True)
)
BATCH = 64
INTERVAL = 750
CONFIG = Path("configs/stage1/1a_printed.toml")
VISION = "model.qwen2_model.model.model.layers"
# The sweep's own baseline; 1a_printed.toml now trains the "wide" winner.
ATTENTION = r"model\.(layers|qwen2_model\.model\.model\.layers)\.\d+\.self_attn\.[qkvo]_proj"


def prepare_printed(prepare):
    from dataEngine.storage import storage_path

    records = storage_path("outputs/data/crops/mozhi_hi/records.jsonl")

    def counts():
        if not records.exists():
            return Counter()
        with records.open(encoding="utf8") as rows:
            return Counter(json.loads(row)["split"] for row in rows)

    split = counts()
    if prepare and (not split["train"] or split["dev"] < 2000):
        cli = [sys.executable, "-m", "dataEngine", "--config", "configs/data/training_data.toml"]
        for step in ("download", "crops"):
            subprocess.run([*cli, step, "--source", "mozhi_hi"], check=True)
        split = counts()
    print("Mozhi Hindi", dict(split), flush=True)
    if not split["train"] or split["dev"] < 2000:
        raise SystemExit(
            f"Missing Mozhi training or validation data at {records}. Use --prepare-data."
        )


def start_tracking(args, out, seed, micro, horizon, count, optimizer):
    # Keep the same W&B run across screening, promotion and crash recovery.
    identity = out / "wandb-id.json"
    if not identity.exists():
        identity.write_text(json.dumps(dict(project=args.project, id=uuid.uuid4().hex[:16])))
    saved = json.loads(identity.read_text())
    if saved["project"] != args.project:
        raise ValueError("Project changed. Use a fresh --output.")
    os.environ["WANDB_LOG_MODEL"] = "false"
    os.environ["WANDB_PROJECT"] = args.project
    import wandb

    offline = os.getenv("WANDB_MODE") == "offline"
    return wandb.init(
        project=args.project,
        id=saved["id"],
        resume=None if offline else "allow",
        mode="offline" if offline else "online",
        name=NAMES[args.worker],
        group=f"printed-1a-{args.plan}",
        job_type="train",
        tags=["1A", "mozhi_hi", args.worker],
        dir=str(out.resolve()),
        config=dict(
            method=args.worker,
            dataset="mozhi_hi",
            seed=seed,
            global_batch=BATCH,
            micro_batch=micro,
            planned_steps=horizon,
            validation_interval=INTERVAL,
            trainable_parameters=count,
            optimizer_name=type(optimizer).__name__,
            initial_lrs=[g["lr"] for g in optimizer.param_groups],
        ),
    )


def setup(model, cfg, method):
    import torch
    from peft import LoraConfig, get_peft_model

    from training.lora import apply_lora, build_optimizer

    if method == "full":
        from bitsandbytes.optim import AdamW8bit
        from torch.utils.checkpoint import checkpoint

        model.requires_grad_(True)
        # SAM normally runs frozen. Recompute its activations during backward.
        sam = model.model.sam_model
        original = sam.forward

        def forward(x):
            if torch.is_grad_enabled():
                return checkpoint(original, x, use_reentrant=False)
            return original(x)

        sam.forward = forward
        model.register_for_auto_class("AutoModel")
        model.config.register_for_auto_class()
        return model, AdamW8bit(model.parameters(), lr=2e-6, weight_decay=0.01)

    if method == "selective":
        n = len(model.get_submodule(VISION))
        if n < 2:
            raise ValueError("Expected at least two vision blocks")
        modules = ["model.projector", f"{VISION}.{n - 2}", f"{VISION}.{n - 1}"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=r"model\.layers\.\d+\.self_attn\.[qkvo]_proj",
                modules_to_save=modules,
            ),
        )
        groups = {"decoder": [], "vision": [], "projector": []}
        for name, p in model.named_parameters():
            if p.requires_grad:
                key = (
                    "vision"
                    if VISION in name
                    else "projector"
                    if "projector" in name
                    else "decoder"
                )
                groups[key].append(p)
        if not all(groups.values()):
            raise RuntimeError("Missing selective parameter group")
        rates = dict(decoder=1e-4, vision=3e-6, projector=1e-5)
        return model, torch.optim.AdamW(
            [{"params": ps, "lr": rates[k]} for k, ps in groups.items()], weight_decay=0.01
        )

    targets = ATTENTION
    if method == "wide":
        # Only dense MLPs. Do not match routed or shared experts.
        targets += (
            r"|model\.(layers|qwen2_model\.model\.model\.layers)\.\d+\.mlp\.(gate|up|down)_proj"
            r"|model\.projector\.layers"
        )
    group = replace(cfg.lora.groups[0], r=16, alpha=32)
    cfg = replace(
        cfg, lora=replace(cfg.lora, r=32, alpha=64, groups=(group,), target_modules=targets)
    )
    model = apply_lora(model, cfg)
    if method == "wide" and not any(".mlp.up_proj.lora_" in k for k, _ in model.named_parameters()):
        raise RuntimeError("Wide LoRA missed dense MLPs")
    return model, build_optimizer(model, cfg)


def worker(args, root, horizon):
    import torch
    from transformers import TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    from models.deepseek_ocr.inputs import collate
    from models.deepseek_ocr.loader import load_model, load_tokenizer
    from training.__main__ import PlannedOrderTrainer
    from training.config import load_config
    from training.data import build_datasets

    method, stop = args.worker, args.stop
    out = root / method
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    seed = cfg.train.seed
    set_seed(seed)
    micro = 1 if method == "full" else args.micro
    base = replace(cfg.model, attn_implementation="eager") if args.eager else cfg.model
    tokenizer = load_tokenizer(base)
    data = replace(
        cfg.data,
        epoch_size=horizon * BATCH,
        num_epochs=1,
        phases=(),
        dev_size=64 if args.benchmark else 2000,
    )
    train, dev, stats = build_datasets(data, tokenizer, cfg.image, seed)
    if len(train) != horizon * BATCH or len(dev) != data.dev_size:
        raise RuntimeError("Unexpected data plan length")
    manifest = json.dumps(
        dict(
            stats=stats,
            seed=seed,
            horizon=horizon,
            micro=args.micro,
            config=cfg.raw,
            attention=base.attn_implementation,
            project=args.project,
            plan=hashlib.sha256(repr((train.plan, dev.plan)).encode()).hexdigest(),
        ),
        sort_keys=True,
        indent=2,
    )
    path = root / "plan.json"
    if path.exists() and path.read_text() != manifest:
        raise RuntimeError("Data or config changed. Use a fresh --output.")
    if not path.exists():
        path.write_text(manifest)
    if (
        not args.benchmark
        and (out / f"{stop}.json").exists()
        and (out / f"checkpoint-{stop}" / "trainer_state.json").exists()
    ):
        return
    model, optimizer = setup(load_model(base), cfg, method)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(method, count, "trainable parameters", flush=True)

    class StopAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 1:
                torch.cuda.synchronize()
                self.start = time.monotonic()
            if state.global_step == stop:
                torch.cuda.synchronize()
                self.end = time.monotonic()
                control.should_training_stop = True
                control.should_evaluate = True
                control.should_save = not benchmark

    benchmark = args.benchmark
    run = None if benchmark else start_tracking(args, out, seed, micro, horizon, count, optimizer)
    timer = StopAt()
    params = TrainingArguments(
        output_dir=str(out),
        seed=seed,
        max_steps=horizon,
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=BATCH // micro,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        eval_strategy="steps",
        eval_steps=INTERVAL,
        logging_steps=25,
        save_strategy="no" if benchmark else "steps",
        save_steps=INTERVAL,
        prediction_loss_only=True,
        label_names=["labels"],
        remove_unused_columns=False,
        dataloader_num_workers=2,
        run_name=NAMES[method],
        report_to=[] if benchmark else ["wandb"],
        skip_memory_metrics=True,
    )
    trainer = PlannedOrderTrainer(
        model=model,
        args=params,
        train_dataset=train,
        eval_dataset=dev,
        data_collator=partial(collate, pad_id=tokenizer.pad_token_id),
        optimizers=(optimizer, None),
        callbacks=[timer],
    )
    last = None if benchmark else get_last_checkpoint(str(out))
    if last:
        # Only resume our own trusted Trainer checkpoints.
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if not last or int(last.rsplit("-", 1)[1]) < stop:
        trainer.train(resume_from_checkpoint=last)
        history = trainer.state.log_history
    else:
        history = json.loads((Path(last) / "trainer_state.json").read_text())["log_history"]
    metrics = next(row for row in reversed(history) if row["step"] == stop and "eval_loss" in row)
    if not math.isfinite(metrics["eval_loss"]):
        raise RuntimeError("Non-finite validation loss")
    if not benchmark:
        for step in range(INTERVAL, stop + 1, INTERVAL):
            tokenizer.save_pretrained(out / f"checkpoint-{step}")
    result = dict(
        method=method,
        step=stop,
        loss=metrics["eval_loss"],
        trainable=count,
        peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
    )
    if benchmark:
        result["seconds_per_step"] = (timer.end - timer.start) / (stop - 1)
        result["estimated_hours_per_750"] = (
            750 * result["seconds_per_step"] + metrics["eval_runtime"] * 2000 / len(dev)
        ) / 3600
    if run is not None:
        if run.offline:
            result["wandb_dir"] = str(Path(run.dir).parent)
            print("Offline W&B run", result["wandb_dir"], flush=True)
        else:
            result["wandb_url"] = run.url
        run.summary.update(result)
        run.finish()
    (out / f"{stop}.json").write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=PROJECT)
    parser.add_argument("--prepare-data", action="store_true", help="Prepare missing Mozhi splits")
    parser.add_argument(
        "--plan",
        choices=["screen", "short", "original"],
        default="screen",
        help="4 x 750 then best 2 to 1500, 4 x 750 only, or 4 x 3000",
    )
    parser.add_argument(
        "--micro", type=int, choices=[1, 2, 4, 8], default=4, help="Full always uses 1"
    )
    parser.add_argument("--eager", action="store_true", help="Use without FlashAttention")
    parser.add_argument("--output", type=Path, default=Path("outputs/runs/1a_sweep"))
    parser.add_argument(
        "--benchmark", action="store_true", help="5 optimizer steps per method, no checkpoints"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--stop", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    horizon = {"screen": 1500, "short": 750, "original": 3000}[args.plan]
    from dataEngine.storage import storage_path
    from tracking import load_env

    load_env()
    root = storage_path(args.output) / (args.plan + ("_bench" if args.benchmark else ""))
    if args.worker:
        worker(args, root, horizon)
        return
    stops = [5] if args.benchmark else list(range(INTERVAL, horizon + 1, INTERVAL))
    if args.dry_run:
        print(
            args.project,
            NAMES,
            root,
            METHODS,
            "validation steps",
            stops,
            "global batch",
            BATCH,
            "total optimizer steps",
            20 if args.benchmark else 4500 if args.plan == "screen" else 4 * horizon,
        )
        return

    import torch

    if (
        int(os.getenv("WORLD_SIZE", "1")) != 1
        or torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
    ):
        parser.error("Expose one BF16-capable CUDA GPU with CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info()
    print(
        torch.cuda.get_device_name(), f"{free / 2**30:.1f}/{total / 2**30:.1f} GiB free", flush=True
    )
    if free < 24 * 2**30:
        parser.error("Insufficient free VRAM for full run. Target a free 40 GB GPU.")
    from bitsandbytes.optim import AdamW8bit  # noqa: F401

    prepare_printed(args.prepare_data)
    methods = METHODS
    summary = []
    failed = []

    def run(method, stop):
        path = root / method / f"{stop}.json"
        process = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.stage1a_sweep",
                *sys.argv[1:],
                "--worker",
                method,
                "--stop",
                str(stop),
            ],
            check=False,
        )
        if process.returncode:
            failed.append((method, stop))
            print("Worker failed", method, stop, process.returncode, flush=True)
            return None
        row = json.loads(path.read_text())
        print(row, flush=True)
        summary.append(row)
        (root / "summary.json").write_text(json.dumps(summary, indent=2))
        return row

    if args.plan == "screen" and not args.benchmark:
        results = [row for method in METHODS if (row := run(method, 750))]
        methods = [r["method"] for r in sorted(results, key=lambda r: r["loss"])[:2]]
        print("Continuing by lowest dev loss", methods, flush=True)
    for method in methods:
        run(method, stops[-1])
    if failed:
        raise SystemExit(f"Failed workers: {failed}. Check the log before resuming.")
    if args.benchmark:
        times = sorted(row["estimated_hours_per_750"] for row in summary)
        low = high = sum(times)
        if args.plan == "screen":
            low += sum(times[:2])
            high += sum(times[-2:])
        elif args.plan == "original":
            low = high = low * 4
        print(f"Projected GPU hours including validation, excluding saves: {low:.2f}–{high:.2f}")


if __name__ == "__main__":
    main()

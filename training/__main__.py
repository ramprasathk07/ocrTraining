"""Training entry point. The same command runs on 1 or N GPUs:

    torchrun --nproc_per_node=N -m training --config configs/stage1/1a_printed.toml
    torchrun --nproc_per_node=1 -m training --config configs/stage1/1a_printed.toml --smoke
    python -m training --config configs/stage1/1a_printed.toml --merge <checkpoint dir>
    torchrun --nproc_per_node=1 -m training --config configs/stage1/1a_printed.toml --profile 20

The config fixes the global batch; gradient accumulation is derived from the GPU count.
Outputs in [train].output_dir: checkpoints, TensorBoard logs, run_manifest.json,
adapter/ (LoRA weights) and merged/ (base + LoRA, the next stage's input).
--merge turns any saved checkpoint (e.g. the best one by dev CER) into <checkpoint>/merged.
--resume continues an interrupted run from the last checkpoint-N in output_dir.
--profile N records training steps 3 .. N+2 as Chrome traces in <output_dir>/profile/ and stops
(training/profiling.py).
W&B / MLflow: on when their keys are in .env (tracking/__init__.py).
"""

import argparse
import json
import logging
import os
import platform
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import peft
import torch
import transformers
from torch.utils.data import SequentialSampler
from transformers import Trainer, TrainingArguments, set_seed
from transformers.integrations import WandbCallback
from transformers.trainer_callback import ProgressCallback
from transformers.trainer_utils import get_last_checkpoint

import tracking
from dataEngine.storage import storage_path
from models.deepseek_ocr.inputs import collate
from models.deepseek_ocr.loader import load_model, load_tokenizer
from tracking.lineage import (
    git_state,
    provenance,
    read_lineage,
    recipe_digest,
    require_clean,
    stamp,
    weights,
)
from training.config import RunConfig, grad_accum_steps, load_config
from training.data import build_datasets
from training.lora import apply_lora, build_optimizer
from training.profiling import ProfileSteps, label_modules
from training.prompts import register_training_run, training_prompts
from training.smoke import run_smoke, write_report

log = logging.getLogger("training")


class PlannedOrderTrainer(Trainer):
    """Reads the pre-planned sample list in order: shuffling, curriculum and epochs are in the plan.

    Under DDP, accelerate hands consecutive batches to different ranks, so every rank gets
    a distinct, deterministic shard.
    """

    def _get_train_sampler(self) -> SequentialSampler:
        return SequentialSampler(self.train_dataset)


BAR_FIELDS = {"loss": "loss", "eval_loss": "dev", "learning_rate": "lr", "grad_norm": "gnorm"}


class LossOnBar(ProgressCallback):
    """The training progress bar also shows the latest loss, dev loss, learning rate, grad norm."""

    def __init__(self):
        super().__init__()
        self.latest: dict[str, str] = {}

    def on_log(self, args, state, control, logs=None, **kwargs):
        super().on_log(args, state, control, logs=logs, **kwargs)
        if not state.is_world_process_zero or self.training_bar is None:
            return
        for key, short in BAR_FIELDS.items():
            if key in (logs or {}):
                self.latest[short] = (
                    f"{logs[key]:.2e}" if key == "learning_rate" else f"{logs[key]:.4f}"
                )
        self.training_bar.set_postfix(self.latest, refresh=True)


class FinalModelWandbCallback(WandbCallback):
    """W&B logging whose end-of-run model upload works with eval_strategy="steps".

    transformers 4.46.3 uploads the final model through a new Trainer built without an
    eval_dataset, which raises when eval_strategy is "steps" (the run then ends "failed").
    """

    def on_train_end(self, args, state, control, **kwargs):
        strategy, args.eval_strategy = args.eval_strategy, "no"
        try:
            super().on_train_end(args, state, control, **kwargs)
        finally:
            args.eval_strategy = strategy


class LineageCallback(transformers.TrainerCallback):
    def __init__(self, manifest):
        self.manifest = manifest
        self.url = None

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero and "wandb" in args.report_to:
            import wandb

            if wandb.run:
                self.url = wandb.run.url
                if "mlflow" in args.report_to:
                    import mlflow

                    if mlflow.active_run():
                        mlflow.set_tag("wandb_run_url", self.url)

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            stamp(
                Path(args.output_dir) / f"checkpoint-{state.global_step}",
                self.manifest,
                state.global_step,
                wandb_url=self.url,
            )


def _write_manifest(
    cfg: RunConfig, world_size: int, accum: int, data_stats: dict, metadata: dict
) -> dict:
    manifest = {
        "config": cfg.raw,
        "resolved": {
            "world_size": world_size,
            "per_device_batch_size": cfg.train.per_device_batch_size,
            "gradient_accumulation_steps": accum,
            "global_batch_size": cfg.train.global_batch_size,
        },
        "stage": {"id": cfg.stage.id, "starts_from": cfg.stage.starts_from},
        "data": data_stats,
        "prompts": training_prompts(cfg),  # evaluation warns when scored with other prompts
        **metadata,
        "code_version": metadata["git"]["commit"],
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "started_at": datetime.now(UTC).isoformat(),
    }
    cfg.train.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.train.output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    return manifest


def train(
    cfg: RunConfig,
    config_path: Path,
    metadata: dict,
    profile_steps: int | None = None,
    resume: bool = False,
) -> None:
    profiling = profile_steps is not None
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    accum = grad_accum_steps(
        cfg.train.global_batch_size, cfg.train.per_device_batch_size, world_size
    )
    tokenizer = load_tokenizer(cfg.model)
    model = apply_lora(load_model(cfg.model), cfg)
    train_ds, dev_ds, data_stats = build_datasets(cfg.data, tokenizer, cfg.image, cfg.train.seed)
    trackers = [] if profiling else tracking.enabled()  # a profiling run is not an experiment
    tracking.label_training_run(cfg.name, cfg.stage.id)
    log.info("tracking: TensorBoard%s", "".join(f", {t}" for t in trackers))

    args = TrainingArguments(
        output_dir=str(cfg.train.output_dir),
        run_name=cfg.name,
        seed=cfg.train.seed,
        per_device_train_batch_size=cfg.train.per_device_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_batch_size,
        gradient_accumulation_steps=accum,
        num_train_epochs=1,  # the plan already holds every epoch
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        warmup_ratio=cfg.train.warmup_ratio,
        lr_scheduler_type=cfg.train.lr_scheduler,
        max_grad_norm=cfg.train.max_grad_norm,
        bf16=True,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=cfg.train.logging_steps,
        save_strategy="no" if profiling else "steps",  # a profiling run saves no model
        save_steps=cfg.train.save_steps,
        eval_strategy="steps",
        eval_steps=cfg.train.eval_steps,
        prediction_loss_only=True,  # never gather (batch × seq × 129K-vocab) logits
        label_names=["labels"],  # PeftModel's forward signature hides `labels` from the Trainer
        report_to=["tensorboard", *trackers],
        dataloader_num_workers=cfg.data.num_workers,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,  # every LoRA module runs on every token
    )
    trainer = PlannedOrderTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=partial(collate, pad_id=tokenizer.pad_token_id),
        optimizers=(build_optimizer(model, cfg), None),  # per-group LRs; Trainer adds the schedule
    )
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(LossOnBar())
    if "wandb" in trackers:
        trainer.remove_callback(WandbCallback)
        trainer.add_callback(FinalModelWandbCallback())
    if profiling:
        label_modules(model)
        trainer.add_callback(ProfileSteps(profile_steps, cfg.train.output_dir / "profile"))
    elif trainer.is_world_process_zero():
        manifest = _write_manifest(cfg, world_size, accum, data_stats, metadata)
        lineage = LineageCallback(manifest)
        trainer.add_callback(lineage)
        register_training_run(cfg, config_path)
    last = None
    if resume and cfg.train.output_dir.is_dir():
        last = get_last_checkpoint(str(cfg.train.output_dir))
    if resume:
        log.info("resuming from %s", last or "the start: no checkpoint yet")
    if last:
        # Trainer's torch.load of rng_state.pth (numpy arrays) fails under torch >= 2.6's
        # weights_only default; the checkpoint is this run's own output
        os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    trainer.train(resume_from_checkpoint=last)  # the planned order makes the skipped batches exact
    if profiling:
        log.info("profile traces in %s", cfg.train.output_dir / "profile")
        return

    trainer.save_model(str(cfg.train.output_dir / "adapter"))
    if trainer.is_world_process_zero():
        step = trainer.state.global_step
        adapter = stamp(cfg.train.output_dir / "adapter", manifest, step, wandb_url=lineage.url)
        save_merged(trainer.model, tokenizer, cfg.train.output_dir / "merged")
        stamp(cfg.train.output_dir / "merged", manifest, step, adapter["sha256"], lineage.url)
        log.info("saved adapter/ and merged/ in %s", cfg.train.output_dir)


def save_merged(model, tokenizer, out_dir: Path) -> None:
    """Base + adapter as one model folder that carries the model's own code.

    Loaded from the hub, the model's config.json points back at the hub repo, whose code would
    then load from its main branch (and only online). Registering the classes copies the
    pinned code files into `out_dir` and points config.json at them.
    """
    merged = model.merge_and_unload()
    merged.register_for_auto_class("AutoModel")
    merged.config.register_for_auto_class()
    merged.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)


def merge(cfg: RunConfig, checkpoint: Path) -> None:
    """Base model (cfg.model) + the checkpoint's adapter → <checkpoint>/merged."""
    info = read_lineage(checkpoint)
    if info:
        manifest = json.loads((checkpoint / "run_manifest.json").read_text("utf8"))
        if weights(checkpoint) != info["sha256"] or manifest["config"]["model"] != cfg.raw["model"]:
            raise ValueError("Checkpoint or parent config does not match training")
        if info.get("parent_sha256") and weights(cfg.model.name_or_path) != info["parent_sha256"]:
            raise ValueError("Parent weights changed")
    save_merged(
        load_model(cfg.model, adapter=checkpoint), load_tokenizer(cfg.model), checkpoint / "merged"
    )
    if info:
        stamp(
            checkpoint / "merged", manifest, info["step"], info["sha256"], info.get("wandb_run_url")
        )
    log.info("merged %s -> %s", checkpoint, checkpoint / "merged")


def smoke(cfg: RunConfig) -> None:
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise SystemExit("run --smoke with one process (--nproc_per_node=1)")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    tokenizer = load_tokenizer(cfg.model)
    model = apply_lora(load_model(cfg.model), cfg)
    if not write_report(run_smoke(model, tokenizer, cfg, device), cfg.train.output_dir):
        raise SystemExit("smoke tests failed; see smoke.json")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m training")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="run the Stage 0 smoke tests and exit")
    parser.add_argument("--merge", type=Path, help="merge this checkpoint's adapter and exit")
    parser.add_argument(
        "--profile", type=int, metavar="N", help="trace training steps 3..N+2, then stop"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue from the last checkpoint in output_dir"
    )
    parser.add_argument("--override", action="append", type=Path, default=[])
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s rank{rank} %(levelname)s %(name)s: %(message)s",
    )
    if args.profile is not None and args.profile < 1:
        parser.error("--profile needs at least 1 step")
    tracking.load_env()
    cfg = load_config(args.config, args.override, args.run_id)
    set_seed(cfg.train.seed)
    if args.smoke:
        smoke(cfg)
    elif args.merge:
        merge(cfg, storage_path(args.merge))
    else:
        metadata = {}
        if not args.profile:
            state = git_state()
            require_clean(state, args.allow_dirty)
            out = cfg.train.output_dir
            previous = out / "run_manifest.json"
            if not args.resume and (
                previous.exists()
                or any(out.glob("checkpoint-*"))
                or (out / "adapter").exists()
                or (out / "merged").exists()
            ):
                parser.error("Run already exists. Use a fresh --run-id or --resume")
            metadata = provenance(cfg, args.config, args.override, state)
            if args.resume:
                if not previous.exists() or not get_last_checkpoint(str(out)):
                    parser.error("No saved run to resume")
                old = json.loads(previous.read_text("utf8"))
                for key in ("parent_model", "dataset_fingerprint"):
                    if old.get(key) != metadata[key]:
                        parser.error(f"Resume mismatch: {key}")
                if recipe_digest(old["config"]) != recipe_digest(cfg.raw):
                    parser.error("Resume mismatch: recipe (only RUNTIME_KEYS may change)")
        train(cfg, args.config, metadata, args.profile, args.resume)


if __name__ == "__main__":
    main()

"""Stage 0 smoke tests S3–S9 on one GPU, before any long run (docs/stages/stage-0 §0.7).

Each check records pass/fail and its numbers in `<output_dir>/smoke.json`.
The run exits non-zero if any check fails.
"""

import json
import logging
import math
import re
import tempfile
import time
from pathlib import Path

import torch

from dataEngine.tasks import get_task, read_split
from models.deepseek_ocr.inputs import IGNORE_INDEX, collate, encode_sample, load_image
from models.deepseek_ocr.train_forward import official_moe
from training.config import RunConfig
from training.inventory import count_by_component

log = logging.getLogger(__name__)


def _to_device(batch: dict, device: torch.device) -> dict:
    moved = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
    moved["images"] = [(p.to(device), g.to(device)) for p, g in batch["images"]]
    return moved


def _expected_lora_params(model) -> int:
    """What LoRA should add, from each module's own rank (groups can differ)."""
    return sum(
        r * (m.in_features + m.out_features)
        for _, m in model.named_modules()
        if hasattr(m, "lora_A")
        for r in m.r.values()
    )


def _group_of(name: str, cfg: RunConfig) -> str:
    return next((g.pattern for g in cfg.lora.groups if re.search(g.pattern, name)), "default")


def _loss_and_grads(model, forward, batch: dict) -> tuple[float, dict[str, torch.Tensor]]:
    model.zero_grad()
    loss = forward(**batch).loss
    loss.backward()
    grads = {n: p.grad.float().flatten() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    return loss.item(), grads


def _compare_forwards(model, batch: dict, cfg: RunConfig) -> dict:
    """S10: batched vision, labelled-positions LM head and sorted MoE (train_forward.py) against
    the official forward on one batch: same loss, same LoRA gradient direction in every group.
    Dropout is off for both, so they see the same network."""
    dropouts = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    rates = [m.p for m in dropouts]
    for m in dropouts:
        m.p = 0.0
    try:
        fast_loss, fast = _loss_and_grads(model, model, batch)
        with official_moe():
            official_loss, official = _loss_and_grads(
                model, model.get_base_model().forward.official, batch
            )
    finally:
        for m, p in zip(dropouts, rates, strict=True):
            m.p = p
    cosine: dict[str, float] = {}
    for group in {_group_of(n, cfg) for n in official}:
        names = [n for n in official if _group_of(n, cfg) == group]
        a = torch.cat([fast[n] for n in names])
        b = torch.cat([official[n] for n in names])
        cosine[group] = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    return {
        "pass": abs(fast_loss - official_loss) < 1e-2 * max(1.0, abs(official_loss))
        and set(fast) == set(official)
        and min(cosine.values()) > 0.99,
        "fast_loss": fast_loss,
        "official_loss": official_loss,
        "grad_cosine_per_group": cosine,
    }


def longest_samples(records, task, root, tokenizer, image_cfg, count):
    from heapq import nlargest

    from PIL import Image

    from models.deepseek_ocr.inputs import image_token_count

    def cost(sample):
        tokens = len(tokenizer.encode(sample.target, add_special_tokens=False))
        if image_cfg.crop_mode:
            with Image.open(sample.image) as image:
                tokens += image_token_count(image.size, image_cfg)
        return tokens

    return nlargest(count, (task(r, root) for r in records), key=cost)


def run_smoke(model, tokenizer, cfg: RunConfig, device: torch.device) -> dict:
    """`model` is the LoRA-wrapped model from training.__main__ (not yet on a device)."""
    root, task = cfg.smoke.image_root, get_task(cfg.smoke.task)
    image_cfg = cfg.smoke.image or cfg.image
    records = read_split(task, cfg.smoke.path, "train", cfg.smoke.splits)
    if not records:
        raise FileNotFoundError(f"smoke source has no train records at {cfg.smoke.path}")
    if any(r.level == "page" for r in records):
        from training.data import drop_long_targets

        records, _ = drop_long_targets(records, cfg.smoke, tokenizer, cfg.data.max_target_tokens)
        if not records:
            raise ValueError("No smoke pages within target budget")
    samples = [task(r, root) for r in records[: cfg.smoke.samples]]
    encoded = [
        encode_sample(s.prompt, s.target, load_image(s.image, s.text_boxes), tokenizer, image_cfg)
        for s in samples
    ]
    checks: dict[str, dict] = {}

    # S2/S3: LoRA sits on the configured modules and nothing else trains.
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    not_lora = [n for n in trainable if "lora_" not in n]
    lora_modules = sum(1 for _, m in model.named_modules() if hasattr(m, "lora_A"))
    expected = _expected_lora_params(model)
    checks["S3_freeze"] = {
        "pass": lora_modules > 0 and not not_lora and sum(trainable.values()) == expected,
        "lora_modules": lora_modules,
        "trainable_params": sum(trainable.values()),
        "expected_params": expected,
        "unexpected_trainable": not_lora[:10],
        "by_component": count_by_component(model),
    }

    # S4: loss positions decode to exactly target + EOS.
    first = encoded[0]
    decoded = tokenizer.decode(
        first["input_ids"][first["labels"] != IGNORE_INDEX], clean_up_tokenization_spaces=False
    )
    checks["S4_label_mask"] = {
        "pass": decoded == samples[0].target + tokenizer.eos_token,
        "decoded_length": len(decoded),
    }

    model.to(device)
    if cfg.train.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    batch = _to_device(collate(encoded, tokenizer.pad_token_id), device)

    # S5/S6: finite loss; gradients reach every LoRA group (the encoder group proves the
    # model's torch.no_grad() around the vision path is disabled).
    loss = model(**batch).loss
    loss.backward()
    with_grad: dict[str, int] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            group = _group_of(name, cfg)
            reached = param.grad is not None and bool(param.grad.abs().sum() > 0)
            with_grad[group] = with_grad.get(group, 0) + reached
    checks["S5_S6_forward_backward"] = {
        "pass": math.isfinite(loss.item()) and all(with_grad.values()),
        "loss": loss.item(),
        "lora_tensors_with_grad_per_group": with_grad,
    }

    checks["S10_fast_forward"] = _compare_forwards(model, batch, cfg)

    # S7: a few steps on the same batch must drive the loss down.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    for _ in range(cfg.smoke.steps):
        optimizer.zero_grad()
        step_loss = model(**batch).loss
        step_loss.backward()
        optimizer.step()
        losses.append(step_loss.item())
    checks["S7_overfit"] = {
        "pass": losses[-1] < 0.5 * losses[0],
        "first": losses[0],
        "last": losses[-1],
    }

    # S8: saved adapter reloads to the same loss.
    model.eval()
    with torch.no_grad():
        before = model(**batch).loss.item()
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder)
        # PEFT's own loader (as PeftModel.from_pretrained) into this model: a second
        # bf16 base model does not fit a 12 GB GPU, nor 8 GB of free host RAM.
        model.load_adapter(folder, adapter_name="reloaded")
        model.set_adapter("reloaded")
        with torch.no_grad():
            after = model(**batch).loss.item()
        model.set_adapter("default")
        model.base_model.delete_adapter("reloaded")
    checks["S8_save_reload"] = {
        "pass": abs(before - after) < 1e-2,
        "before": before,
        "after": after,
    }

    # S9: speed and peak memory on the longest samples at the configured micro-batch.
    # Rank by actual sequence length, including page tiles. Character count alone
    # misses long tokenizations and the memory cost of multi-tile pages.
    long_samples = longest_samples(
        records, task, root, tokenizer, image_cfg, cfg.train.per_device_batch_size
    )
    long_batch = _to_device(
        collate(
            [
                encode_sample(
                    s.prompt, s.target, load_image(s.image, s.text_boxes), tokenizer, image_cfg
                )
                for s in long_samples
            ],
            tokenizer.pad_token_id,
        ),
        device,
    )
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    start, steps = time.perf_counter(), 3
    for _ in range(steps):
        model(**long_batch).loss.backward()
    torch.cuda.synchronize(device)
    seconds = (time.perf_counter() - start) / steps
    tokens = int(long_batch["attention_mask"].sum())
    checks["S9_speed_memory"] = {
        "pass": True,
        "micro_batch": len(long_samples),
        "seq_len": long_batch["input_ids"].shape[1],
        "seconds_per_step": seconds,
        "tokens_per_second": tokens / seconds,
        "peak_memory_gb": torch.cuda.max_memory_allocated(device) / 2**30,
    }
    return checks


def write_report(checks: dict, out_dir: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name, result in checks.items():
        log.info(
            "%s %s %s",
            "PASS" if result["pass"] else "FAIL",
            name,
            {k: v for k, v in result.items() if k != "pass"},
        )
    return all(result["pass"] for result in checks.values())

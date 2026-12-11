"""Reference models (DeepSeek-OCR v1, Baidu Unlimited-OCR 1 and 2) through their own `infer`.

Baselines only: never trained here, so no adapter and none of the OCR-2 training patches. Their
input encoding (DeepEncoder v1: SAM + CLIP) differs from OCR-2's, so their pinned official
`infer` builds the inputs. The only change is the output budget: the eval item's
`max_new_tokens` and `no_repeat_ngram_size`, as for OCR-2 (their own defaults allow 8K-32K tokens).
`[model].infer` in the eval config passes extra `infer` arguments, plus `prompt` (the model's
native OCR prompt, instead of the task's) and `strip` (marker strings removed from the output).
"""

import inspect
import tempfile
from pathlib import Path

import torch

from models.deepseek_ocr.inputs import ImageConfig


@torch.inference_mode()
def generate_reference(
    model,
    tokenizer,
    prompt: str,
    image: Path,
    cfg: ImageConfig,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    infer: dict,
) -> tuple[str, bool]:
    """(text, finished) as models.deepseek_ocr.generate.generate_text returns them."""
    extra = dict(infer)
    prompt, strip = extra.pop("prompt", prompt), extra.pop("strip", [])
    with tempfile.TemporaryDirectory() as out:  # infer insists on an output folder
        common = {
            "prompt": prompt,
            "image_file": str(image),
            "output_path": out,
            "base_size": cfg.base_size,
            "image_size": cfg.image_size,
            "crop_mode": cfg.crop_mode,
            "eval_mode": True,
        }
        if "max_new_tokens" in inspect.signature(model.infer).parameters:  # Unlimited-OCR 2
            result = model.infer(
                tokenizer,
                **common,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=no_repeat_ngram_size,
                return_dict=True,
                **extra,
            )
            text, finished = result["text"], result.get("finish") != "length"
        else:  # v1 / Unlimited-OCR: `infer` calls self.generate with its own budget; cap it
            seen, generate = {}, model.generate

            def capped(*args, **kwargs):
                kwargs.pop("max_length", None)
                kwargs.update(
                    max_new_tokens=max_new_tokens, no_repeat_ngram_size=no_repeat_ngram_size
                )
                seen["ids"] = generate(*args, **kwargs)
                return seen["ids"]

            model.generate = capped
            try:
                text = model.infer(tokenizer, **common, **extra)
            finally:
                del model.generate  # the class method again
            finished = int(seen["ids"][0, -1]) == tokenizer.eos_token_id
    for marker in strip:
        text = text.replace(marker, "")
    return text.strip(), finished

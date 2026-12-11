"""Load DeepSeek-OCR 2 (official code, pinned revision) and, optionally, a LoRA adapter."""

import contextlib
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from models.deepseek_ocr.train_forward import use_fast_training_forward

# Decoder attention: the model code maps only these two ("mha_eager" / "mha_flash_attention_2").
# DeepEncoder V2 always uses sdpa internally.
ATTENTION_IMPLEMENTATIONS = ("eager", "flash_attention_2")
SUPPORTED_VISION = "deepencoderv2"  # OCR-2: SAM tokenizer + Qwen2-based DeepEncoder V2


class _TorchWithoutNoGrad:
    """`torch` as the model's own module sees it, except that `no_grad` does nothing.

    The official forward runs SAM, DeepEncoder V2 and the projector inside torch.no_grad(),
    which cuts every gradient to encoder LoRA. Without it, frozen parts still record no graph,
    because nothing in them requires a gradient. Inference stays under torch.inference_mode().
    """

    no_grad = staticmethod(contextlib.nullcontext)

    def __getattr__(self, name: str):
        return getattr(torch, name)


def allow_vision_gradients(model) -> None:
    """Let gradients flow through the vision path of a loaded model (see _TorchWithoutNoGrad)."""
    sys.modules[type(model.model).__module__].torch = _TorchWithoutNoGrad()


def sam_in_math_attention(model) -> None:
    """SAM's attention in the MATH SDPA backend.

    ROCm's memory-efficient kernel gets SAM's relative-position bias wrong (MI300X, torch
    2.6.0+rocm6.2.4: SAM features at cosine 0.82 against MATH; CUDA is fine). DeepEncoder V2
    agrees with MATH (0.9999), so it keeps the faster kernel.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sam = model.model.sam_model
    forward = sam.forward

    def math_forward(*args, **kwargs):
        with sdpa_kernel(SDPBackend.MATH):
            return forward(*args, **kwargs)

    sam.forward = math_forward


def silence_model_prints(model) -> None:
    """The official forward prints feature shapes for every image: thousands of lines per run."""
    sys.modules[type(model.model).__module__].print = lambda *args, **kwargs: None


@dataclass(frozen=True)
class ModelConfig:
    name_or_path: str
    revision: str
    attn_implementation: str
    # set for reference models (DeepSeek-OCR v1, Unlimited-OCR): eval through their own `infer`
    # with these extra arguments (models.deepseek_ocr.reference); never trained here
    infer: dict | None = None

    def __post_init__(self) -> None:
        if self.attn_implementation not in ATTENTION_IMPLEMENTATIONS:
            raise ValueError(f"attn_implementation must be one of {ATTENTION_IMPLEMENTATIONS}")


@contextlib.contextmanager
def _optional_triton(cfg: ModelConfig):
    """Unlimited-OCR 2 imports its Triton kernels only lazily, each with a torch fallback, but
    transformers checks every import of its code up front. Without Triton (Windows), hide it
    from that check for reference models and pick the torch paths."""
    from transformers import dynamic_module_utils

    if cfg.infer is None or importlib.util.find_spec("triton") is not None:
        yield
        return
    os.environ.setdefault("INDEXER_SCORE_TRITON", "0")
    get_imports = dynamic_module_utils.get_imports
    dynamic_module_utils.get_imports = lambda file: [i for i in get_imports(file) if i != "triton"]
    try:
        yield
    finally:
        dynamic_module_utils.get_imports = get_imports


def load_tokenizer(cfg: ModelConfig):
    from transformers import AutoTokenizer

    with _optional_triton(cfg):
        return AutoTokenizer.from_pretrained(
            cfg.name_or_path, revision=cfg.revision, trust_remote_code=True
        )


def load_model(cfg: ModelConfig, adapter: Path | None = None):
    """bf16 model on CPU (the caller moves it to its device), plus a LoRA adapter if given."""
    from transformers import AutoModel

    with _optional_triton(cfg):
        model = AutoModel.from_pretrained(
            cfg.name_or_path,
            revision=cfg.revision,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            _attn_implementation=cfg.attn_implementation,
        )
    if cfg.infer is not None:  # reference model: official code as is, no adapter
        if adapter is not None:
            raise ValueError(f"{cfg.name_or_path}: reference models take no adapter")
        silence_model_prints(model)
        if importlib.util.find_spec("triton") is None:  # Unlimited-OCR 2: torch attention path
            for module in model.modules():
                if hasattr(module, "use_triton"):
                    module.use_triton = False
        return model
    vision = model.config.vision_config
    vision_name = (
        vision.get("model_name")
        if isinstance(vision, dict)
        else getattr(vision, "model_name", None)
    )
    if vision_name != SUPPORTED_VISION:
        raise NotImplementedError(
            f"vision encoder {vision_name!r}: only the DeepSeek-OCR 2 ({SUPPORTED_VISION}) "
            "input encoding exists"
        )
    if torch.version.hip:
        sam_in_math_attention(model)
    allow_vision_gradients(model)
    silence_model_prints(model)
    use_fast_training_forward(model)  # with labels only: generation keeps the official forward
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model

"""Training forward for DeepSeek-OCR 2: the official loss, computed faster.

The official forward (modeling_deepseekocr2.py, DeepseekOCR2Model.forward) runs the vision path
one image at a time, and DeepseekOCR2ForCausalLM.forward takes the LM head and an fp32
cross-entropy over every position, image and prompt included. With labels, this forward
- sends every same-size view of the micro-batch through SAM → DeepEncoder V2 → projector in one
  call (tiles, global view, separator stay in the official order per sample);
- runs the LM head only at positions that have a label (a crop has ~10 of ~300);
- runs each decoder MoE layer's experts on tokens sorted by expert: one GPU sync per layer
  instead of two per expert (the official training loop indexes with a boolean mask per expert).
The loss is the official one up to float summation order (smoke S10). Without labels
(generation) the official forward runs unchanged.
"""

import contextlib
import functools
import sys
import types

import torch
from torch.nn import functional
from transformers.modeling_outputs import CausalLMOutputWithPast

from models.deepseek_ocr.inputs import IGNORE_INDEX

SAM_CHUNK = 4  # SAM is frozen (no graph); chunks bound MATH attention memory on ROCm


def image_features(model, images: list[tuple[torch.Tensor, torch.Tensor]]) -> list[torch.Tensor]:
    """Per sample: image-token embeddings, tiles (if any) + global view + view separator."""
    core = model.model
    has_tiles = torch.stack([patches.abs().sum() != 0 for patches, _ in images]).tolist()
    tiles = [patches for (patches, _), t in zip(images, has_tiles, strict=True) if t]
    views = [view for _, view in images] + tiles
    by_size: dict[int, list[int]] = {}
    for i, view in enumerate(views):
        by_size.setdefault(view.shape[-1], []).append(i)
    features: list[torch.Tensor] = [None] * len(views)
    for members in by_size.values():
        stacked = torch.cat([views[i] for i in members])
        sam = torch.cat([core.sam_model(chunk) for chunk in stacked.split(SAM_CHUNK)])
        out = core.projector(core.qwen2_model(sam))
        for i, f in zip(members, out.split([views[i].shape[0] for i in members]), strict=True):
            features[i] = f.flatten(0, 1)
    tile_features = iter(features[len(images) :])
    separator = core.view_seperator[None, :]
    return [
        torch.cat([next(tile_features), view, separator] if t else [view, separator])
        for view, t in zip(features[: len(images)], has_tiles, strict=True)
    ]


def training_loss(model, input_ids, attention_mask, labels, images, images_seq_mask):
    """Mean cross-entropy over the labelled positions, as the official forward computes it."""
    core = model.model
    embeds = core.get_input_embeddings()(input_ids)
    features = torch.cat(image_features(model, images)).to(embeds.dtype)
    if features.shape[0] != int(images_seq_mask.sum()):  # a wrong count would shift every token
        raise ValueError(
            f"{features.shape[0]} image features for {int(images_seq_mask.sum())} image tokens"
        )
    embeds = embeds.masked_scatter(images_seq_mask.unsqueeze(-1), features)
    hidden = (
        super(type(core), core)  # DeepseekV2Model.forward: the decoder alone
        .forward(
            input_ids=None,
            attention_mask=attention_mask,
            inputs_embeds=embeds,
            use_cache=False,
            return_dict=True,
        )
        .last_hidden_state
    )
    scored = labels[:, 1:] != IGNORE_INDEX
    logits = model.lm_head(hidden[:, :-1][scored]).float()
    return functional.cross_entropy(logits, labels[:, 1:][scored])


_FAST_MOE = {"on": True}


@contextlib.contextmanager
def official_moe():
    """Run the official MoE expert loop inside this block (smoke S10 compares the two)."""
    _FAST_MOE["on"] = False
    try:
        yield
    finally:
        _FAST_MOE["on"] = True


def moe_forward(self, hidden_states):
    """DeepseekV2MoE.forward with the training branch on expert-sorted tokens.

    Same routing, expert MLPs, fp32 weighting and auxiliary loss as the official loop.
    """
    if not (self.training and _FAST_MOE["on"]):
        return self.official_forward(hidden_states)
    identity, shape = hidden_states, hidden_states.shape
    topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
    tokens = hidden_states.view(-1, shape[-1])
    expert_of = topk_idx.view(-1)
    order = expert_of.argsort()
    token_of = order // self.num_experts_per_tok
    counts = expert_of.bincount(minlength=len(self.experts)).tolist()  # the one sync
    chunks = tokens[token_of].split(counts)
    outputs = [e(x) for e, x in zip(self.experts, chunks, strict=True) if x.shape[0]]
    weighted = torch.cat(outputs) * topk_weight.view(-1)[order].unsqueeze(-1)
    y = torch.zeros(tokens.shape, dtype=weighted.dtype, device=tokens.device)
    y = y.index_add_(0, token_of, weighted).to(hidden_states.dtype).view(shape)
    y = sys.modules[type(self).__module__].AddAuxiliaryLoss.apply(y, aux_loss)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def use_fast_training_forward(model) -> None:
    """Route the loaded model's forward through training_loss whenever labels are given.

    Set on the instance, so PEFT and DDP wrappers still call it through their own forward.
    """
    official = model.forward

    @functools.wraps(official)  # generate() checks its kwargs against forward's signature
    def forward(*args, labels=None, images=None, images_seq_mask=None, **kwargs):
        if labels is None or args or kwargs.get("past_key_values") is not None:
            return official(
                *args, labels=labels, images=images, images_seq_mask=images_seq_mask, **kwargs
            )
        loss = training_loss(
            model,
            kwargs["input_ids"],
            kwargs.get("attention_mask"),
            labels,
            images,
            images_seq_mask,
        )
        return CausalLMOutputWithPast(loss=loss)

    forward.official = official  # smoke S10 compares the two
    model.forward = forward
    for module in model.modules():
        if type(module).__name__ == "DeepseekV2MoE":
            module.official_forward = module.forward
            module.forward = types.MethodType(moe_forward, module)

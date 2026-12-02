"""Training forward for DeepSeek-OCR 2: the official loss, computed faster.

The official forward (modeling_deepseekocr2.py, DeepseekOCR2Model.forward) runs the vision path
one image at a time, and DeepseekOCR2ForCausalLM.forward takes the LM head and an fp32
cross-entropy over every position, image and prompt included. With labels, this forward
- sends every same-size view of the micro-batch through SAM → DeepEncoder V2 → projector in one
  call (tiles, global view, separator stay in the official order per sample);
- runs the LM head only at positions that have a label (a crop has ~10 of ~300).
The loss is the official one up to float summation order (smoke S10). Without labels
(generation) the official forward runs unchanged.
"""

import torch
from torch.nn import functional
from transformers.modeling_outputs import CausalLMOutputWithPast

from models.deepseek_ocr.inputs import IGNORE_INDEX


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
        out = core.projector(core.qwen2_model(core.sam_model(stacked)))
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


def use_fast_training_forward(model) -> None:
    """Route the loaded model's forward through training_loss whenever labels are given.

    Set on the instance, so PEFT and DDP wrappers still call it through their own forward.
    """
    official = model.forward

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

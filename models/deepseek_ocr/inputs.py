"""DeepSeek-OCR 2 input encoding: image preprocessing, token layout, labels, batching.

Mirrors `infer()` and `dynamic_preprocess()` in the model's own code (Apache-2.0,
deepseek-ai/DeepSeek-OCR-2 at the revision pinned in config). Training, evaluation and the
official inference therefore see identical inputs.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

IMAGE_TOKEN = "<image>"
IMAGE_TOKEN_ID = 128815
BOS_ID = 0
EOS_ID = 1
IGNORE_INDEX = -100
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4
TILE_SIZE = 768  # dynamic_preprocess tile size in OCR-2
ENCODER_SIZES = (768, 1024)  # DeepEncoder V2 has learned queries only for these (144 / 256)
PAD_RGB = (127, 127, 127)  # int(0.5 * 255): the model pads with its normalisation mean


@dataclass(frozen=True)
class ImageConfig:
    """The model's own preprocessing knobs.

    crop_mode = true: 1024 global view + 768 tiles for large images (the model's default).
    crop_mode = false: one view of `image_size` (768 or 1024); `base_size` only sizes the
    empty tile tensor.
    """

    base_size: int
    image_size: int
    crop_mode: bool

    def __post_init__(self) -> None:
        if self.crop_mode and (self.base_size, self.image_size) != (1024, TILE_SIZE):
            raise ValueError("crop_mode needs base_size = 1024 (global view), image_size = 768")
        if not self.crop_mode and self.image_size not in ENCODER_SIZES:
            raise ValueError(f"image_size must be one of {ENCODER_SIZES} (DeepEncoder V2 queries)")


@dataclass(frozen=True)
class EncodedImage:
    patches: torch.Tensor  # (tiles, 3, 768, 768), or zeros(1, 3, base, base) without tiles
    global_view: torch.Tensor  # (1, 3, size, size)
    tiles: tuple[int, int]  # (tiles across, tiles down)
    num_tokens: int  # image-token positions this image occupies in the sequence


def load_image(path: Path, text_boxes: tuple[tuple[int, int, int, int], ...] = ()) -> Image.Image:
    """Open as RGB with EXIF rotation applied, as the model's `load_image` does."""
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    if not text_boxes:
        return rgb
    # Preserve page geometry, hiding English remnants, headers and other unlabeled content.
    canvas = Image.new("RGB", rgb.size, "white")
    for x0, y0, x1, y1 in text_boxes:
        if not (0 <= x0 < x1 <= rgb.width and 0 <= y0 < y1 <= rgb.height):
            raise ValueError(f"Region outside {path}")
        canvas.paste(rgb.crop((x0, y0, x1, y1)), (x0, y0))
    return canvas


def to_tensor(image: Image.Image) -> torch.Tensor:
    """ToTensor + Normalize(mean=0.5, std=0.5) → bf16 (3, H, W), as BasicImageTransform."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy((array - 0.5) / 0.5).permute(2, 0, 1).to(torch.bfloat16)


def _queries(size: int) -> int:
    return math.ceil((size // PATCH_SIZE) / DOWNSAMPLE_RATIO)


def _closest_aspect_ratio(
    aspect_ratio: float, ratios: list[tuple[int, int]], width: int, height: int
) -> tuple[int, int]:
    best_diff, best = float("inf"), (1, 1)
    area = width * height
    for ratio in ratios:
        diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if diff < best_diff:
            best_diff, best = diff, ratio
        elif diff == best_diff and area > 0.5 * TILE_SIZE * TILE_SIZE * ratio[0] * ratio[1]:
            best = ratio
    return best


def _tile_grid(size: tuple[int, int], min_num: int = 2, max_num: int = 6) -> tuple[int, int]:
    width, height = size
    ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda r: r[0] * r[1],
    )
    return _closest_aspect_ratio(width / height, ratios, width, height)


def image_token_count(size: tuple[int, int], cfg: ImageConfig) -> int:
    if not cfg.crop_mode:
        return _queries(cfg.image_size) ** 2 + 1
    tiles = math.prod(_tile_grid(size)) if max(size) > TILE_SIZE else 0
    return _queries(cfg.base_size) ** 2 + 1 + _queries(cfg.image_size) ** 2 * tiles


def _tile(
    image: Image.Image, min_num: int = 2, max_num: int = 6
) -> tuple[list[Image.Image], tuple[int, int]]:
    """Resize to a grid of 768px tiles closest to the image's aspect ratio."""
    across, down = _tile_grid(image.size, min_num, max_num)
    resized = image.resize((TILE_SIZE * across, TILE_SIZE * down))
    tiles = [
        resized.crop((x * TILE_SIZE, y * TILE_SIZE, (x + 1) * TILE_SIZE, (y + 1) * TILE_SIZE))
        for y in range(down)
        for x in range(across)
    ]
    return tiles, (across, down)


def encode_image(image: Image.Image, cfg: ImageConfig) -> EncodedImage:
    """Pixels and token count for one image, following infer() branch by branch."""
    tiles: list[Image.Image] = []
    grid = (1, 1)
    num_tokens = image_token_count(image.size, cfg)
    if cfg.crop_mode:
        if image.size[0] > TILE_SIZE or image.size[1] > TILE_SIZE:
            tiles, grid = _tile(image)
        global_view = ImageOps.pad(image, (cfg.base_size, cfg.base_size), color=PAD_RGB)
    else:
        if cfg.image_size <= TILE_SIZE:
            image = image.resize(
                (cfg.image_size, cfg.image_size)
            )  # the model stretches small modes
        global_view = ImageOps.pad(image, (cfg.image_size, cfg.image_size), color=PAD_RGB)

    patches = (
        torch.stack([to_tensor(t) for t in tiles])
        if tiles
        else torch.zeros((1, 3, cfg.base_size, cfg.base_size), dtype=torch.bfloat16)
    )
    return EncodedImage(patches, to_tensor(global_view).unsqueeze(0), grid, num_tokens)


def encode_sample(
    prompt: str, target: str | None, image: Image.Image, tokenizer, cfg: ImageConfig
) -> dict:
    """Token ids, labels and image tensors for one sample.

    Layout: [BOS] prompt-before-<image> [IMAGE × n] prompt-after target [EOS].
    Loss only on target + EOS. `target=None` builds a generation prompt.
    """
    if prompt.count(IMAGE_TOKEN) != 1:
        raise ValueError(f"prompt must contain exactly one {IMAGE_TOKEN}: {prompt!r}")
    before, after = prompt.split(IMAGE_TOKEN)
    encoded = encode_image(image, cfg)
    head = [BOS_ID, *tokenizer.encode(before, add_special_tokens=False)]
    tail = tokenizer.encode(after, add_special_tokens=False)
    prompt_ids = head + [IMAGE_TOKEN_ID] * encoded.num_tokens + tail
    target_ids = (
        [] if target is None else [*tokenizer.encode(target, add_special_tokens=False), EOS_ID]
    )

    image_mask = (
        [False] * len(head) + [True] * encoded.num_tokens + [False] * (len(tail) + len(target_ids))
    )
    return {
        "input_ids": torch.tensor(prompt_ids + target_ids),
        "labels": torch.tensor([IGNORE_INDEX] * len(prompt_ids) + target_ids),
        "images_seq_mask": torch.tensor(image_mask),
        "patches": encoded.patches,
        "global_view": encoded.global_view,
        "tiles": torch.tensor(encoded.tiles),
    }


def _pad(rows: list[torch.Tensor], value: int | bool, length: int) -> torch.Tensor:
    out = torch.full((len(rows), length), value, dtype=rows[0].dtype)
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


def collate(batch: list[dict], pad_id: int) -> dict:
    """Right-pad a list of encoded samples into the keyword arguments of the model's forward."""
    length = max(len(item["input_ids"]) for item in batch)
    input_ids = _pad([item["input_ids"] for item in batch], pad_id, length)
    return {
        "input_ids": input_ids,
        "attention_mask": _pad([torch.ones_like(item["input_ids"]) for item in batch], 0, length),
        "labels": _pad([item["labels"] for item in batch], IGNORE_INDEX, length),
        "images_seq_mask": _pad([item["images_seq_mask"] for item in batch], False, length),
        "images": [(item["patches"], item["global_view"]) for item in batch],
        "images_spatial_crop": torch.stack([item["tiles"] for item in batch]),
    }

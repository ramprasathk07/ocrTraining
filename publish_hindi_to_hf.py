#!/usr/bin/env python3
"""Publish the Hindi printed OCR adapter, model card, metrics, and charts to HF."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from hf_publish_common import upload_release

ROOT = Path(__file__).resolve().parent
RELEASE_DIR = ROOT / "hf-release-hindi"
BASE_MODEL = "deepseek-ai/DeepSeek-OCR-2"
BASE_REVISION = "aaa02f3811945a91062062994c5c4a3f4c0af2b0"


def main() -> int:
    """Upload the Stage 1A Hindi-only release to a public repo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo ID: owner/model-name")
    args = parser.parse_args()

    config_path = RELEASE_DIR / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA":
        parser.error(f"Expected a LoRA adapter in {config_path}")
    if config.get("base_model_name_or_path") != BASE_MODEL or config.get("revision") != BASE_REVISION:
        parser.error(f"The Hindi adapter must target {BASE_MODEL} at revision {BASE_REVISION}")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    upload_release(
        repo_id=args.repo_id,
        release_dir=RELEASE_DIR,
        commit_message="Publish Hindi printed OCR LoRA, model card, metrics, and charts",
        required_files=(
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "evaluation-metrics.json",
            "training-loss.png",
            "evaluation-cer.png",
            "SHA256SUMS.txt",
        ),
        gated=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared helpers for publishing the prepared OCR adapter releases to Hugging Face."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from huggingface_hub import HfApi, get_token
from tracking import load_env

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent


def upload_release(
    repo_id: str,
    release_dir: Path,
    commit_message: str,
    required_files: Iterable[str],
    gated: Literal["manual", "auto", False] = False,
) -> str:
    """Create a public model repo, set access mode, and upload the prepared files."""
    missing = [name for name in required_files if not (release_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Release folder {release_dir} is missing: {', '.join(missing)}")

    load_env(ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN") or get_token()
    if not token:
        raise RuntimeError("Set HF_TOKEN or HF_HUB_TOKEN, or log in with `hf auth login` first.")

    api = HfApi(token=token)
    identity = api.whoami()
    repo_url = api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=False,
        exist_ok=True,
    )
    repo = api.repo_info(repo_id=repo_id, repo_type="model")
    if repo.private:
        raise RuntimeError(
            f"{repo_id} already exists as a private repo. Make it public on Hugging Face before uploading."
        )
    # Set the requested access mode after confirming an existing repository is
    # public; this applies equally to new repositories and existing ones.
    api.update_repo_settings(repo_id=repo_id, repo_type="model", gated=gated)

    with tempfile.TemporaryDirectory(prefix="ocr-hf-release-") as temp_dir:
        upload_dir = Path(temp_dir) / release_dir.name
        shutil.copytree(release_dir, upload_dir)
        adapter_config_path = upload_dir / "adapter_config.json"
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        if not isinstance(adapter_config.get("task_type"), str):
            # OCR-2 generates text autoregressively; Hub adapter metadata requires
            # a string here, while PEFT's default task_type is null.
            adapter_config["task_type"] = "CAUSAL_LM"
            adapter_config_path.write_text(
                json.dumps(adapter_config, indent=2) + "\n",
                encoding="utf-8",
            )
        card_path = upload_dir / "README.md"
        card_text = card_path.read_text(encoding="utf-8")
        card_path.write_text(
            card_text.replace("YOUR-HF-REPO-ID", repo_id),
            encoding="utf-8",
        )
        api.upload_folder(
            folder_path=str(upload_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )

    access = "manual approval required" if gated == "manual" else "public file access"
    logger.info(
        "Published %s as %s (%s; authenticated account: %s)",
        release_dir.name,
        repo_url,
        access,
        identity.get("name"),
    )
    return str(repo_url)

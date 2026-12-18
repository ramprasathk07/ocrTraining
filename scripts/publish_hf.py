"""Validate and stage an allowlisted adapter release before contacting the Hub."""

import argparse
import json
import shutil
import tempfile
import tomllib
from pathlib import Path

from tracking import load_env
from tracking.lineage import read_lineage, sha256


def prepare(cfg, dest):
    src = Path(cfg["release_dir"])
    lineage = read_lineage(src)
    # Fail closed: only the two hand-reviewed releases that predate lineage.json may skip it.
    if not lineage and not cfg.get("legacy_release"):
        raise ValueError("Missing lineage.json")
    if (
        lineage.get("restrictions")
        or cfg["privacy_tier"] != "public"
        or cfg["stage"] not in {"1A", "1B", "1M"}
        or lineage.get("privacy_tier", "public") != "public"
        or lineage.get("stage_id", cfg["stage"]) != cfg["stage"]
    ):
        raise ValueError("Private or unapproved release")
    for name in cfg["required_files"]:
        if Path(name).name != name or (src / name).is_symlink():
            raise ValueError("Unsafe release path")
        shutil.copyfile(src / name, dest / name)
    file = dest / "adapter_config.json"
    config = json.loads(file.read_text("utf8"))
    if (
        config.get("peft_type") != "LORA"
        or config.get("base_model_name_or_path") != cfg["base_model"]
        or config.get("revision") != cfg["base_revision"]
    ):
        raise ValueError("Unexpected adapter base, revision or type")
    if cfg["stage"] == "1M":
        composition = json.loads((dest / "adapter_composition.json").read_text("utf8"))
        if (
            composition.get("published_checkpoint") != "Stage 1M, step 6250"
            or cfg["gated"] != "manual"
        ):
            raise ValueError("Unexpected multilingual release")
    weight = "adapter_model.safetensors"
    actual = sha256(dest / weight)
    if (
        actual != cfg["adapter_sha256"]
        or actual != lineage.get("sha256", actual)
        or (dest / "SHA256SUMS.txt").read_text().split() != [actual, weight]
    ):
        raise ValueError("Adapter checksum mismatch")
    config["task_type"] = "CAUSAL_LM"
    file.write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    card = dest / "README.md"
    card.write_text(
        card.read_text("utf8").replace("YOUR-HF-REPO-ID", cfg["repo_id"]), encoding="utf8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cfg = tomllib.loads(args.config.read_text("utf8"))
    repo = cfg["repo_id"]
    with tempfile.TemporaryDirectory() as tmp:
        prepare(cfg, Path(tmp))
        print("Validated", repo, cfg["adapter_sha256"])
        if not args.dry_run:
            import os

            from huggingface_hub import HfApi, get_token

            load_env()
            token = os.getenv("HF_TOKEN") or os.getenv("HF_HUB_TOKEN") or get_token()
            if not token:
                raise RuntimeError("Missing Hugging Face credentials")
            api = HfApi(token=token)
            api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
            if api.repo_info(repo).private:
                raise ValueError("Existing repository is private")
            api.update_repo_settings(repo_id=repo, repo_type="model", gated=cfg["gated"])
            api.upload_folder(
                folder_path=tmp,
                repo_id=repo,
                repo_type="model",
                commit_message=f"Release OCR adapter {cfg['stage']}",
            )
    print(f"git tag -a model/{args.config.stem}-v1 -m '{repo}'")


if __name__ == "__main__":
    main()

"""Restore the private golden archive, prepare public data and optionally run the GPU job."""

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from dataEngine.storage import storage_root
from evaluation.shortlist import GOLDEN, cohort, config, prepare
from tracking import load_env

PROJECTS = ("hindi-fir-ocr", "hindi-doc-ocr-stage1b", "hindi-doc-ocr-stage1b-MI300X")


def restore(root, checksum):
    archive = root / "golden-data.tar.gz"
    target = root / "dataEngine/data/test_data"
    if (target / "src_golden").is_dir() and (target / "id_overrides.toml").is_file():
        print("Using existing golden inputs", flush=True)
        return
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"Incomplete golden inputs in {target}. Inspect before restoring.")
    if not archive.is_file():
        raise SystemExit(f"Upload the private backup to {archive}")
    if checksum:
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum.lower():
                raise SystemExit("Golden archive checksum mismatch. Transfer it again.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(temp, filter="data")
        source = Path(temp) / "dataEngine/data/test_data"
        if not (source / "src_golden").is_dir() or not (source / "id_overrides.toml").is_file():
            raise SystemExit("Expected src_golden and id_overrides.toml in the private archive")
        source.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", help="Expected SHA-256 of golden-data.tar.gz")
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--golden-only", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    load_env()
    root = storage_root()
    if root is None or root.resolve().is_relative_to(Path.cwd().resolve()):
        parser.error("Set OCR_DATA_ROOT to an absolute directory outside the checkout")
    if args.workers < 1:
        parser.error("--workers must be positive")
    root.mkdir(parents=True, exist_ok=True)
    print(f"Restoring data under {root}", flush=True)
    restore(root, args.sha256)
    prepare("golden", args.workers)
    pages = Path(config(GOLDEN)["golden"]["out_dir"]) / "pages.jsonl"
    with pages.open(encoding="utf8") as stream:
        count = sum(1 for line in stream if line.strip())
    _, golden = cohort("golden", 500)
    print(f"Golden: {count} pages and {golden['n']} regions", flush=True)
    if (count, golden["n"]) != (49, 538):
        raise SystemExit("Expected 49 pages and 538 golden test regions")
    if args.golden_only:
        return
    prepare("public", args.workers)
    _, public = cohort("public", 500)
    print(f"Public: {public['categories']}", flush=True)
    print("All 2538 inputs verified", flush=True)
    if args.evaluate:
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.evaluate_wandb_latest",
            "--entity",
            "New_103",
            "--top",
            "5",
            "--test-size",
            "500",
            "--nproc",
            "1",
            "--skip-data-prep",
            "--baselines",
            "--output",
            "outputs/eval/hi_en_4x500.json",
        ]
        for project in PROJECTS:
            command.extend(["--project", project])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

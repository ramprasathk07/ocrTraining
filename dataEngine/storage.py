"""Keep data, checkpoints and reports under an optional common storage directory."""

import os
import tomllib
from collections.abc import Sequence
from pathlib import Path

import tracking

PREFIXES = ("downloads", "dataEngine/data", "outputs", "report", "ckpt_mi300x")
PATH_KEYS = {
    "path",
    "root",
    "data_root",
    "dest",
    "out_dir",
    "output_dir",
    "prompts_dir",
    "report_dir",
    "overrides_file",
    "pages",
    "splits",
    "words",
    "name_or_path",
}


def storage_root() -> Path | None:
    value = os.environ.get("OCR_DATA_ROOT", "").strip()
    if not value:
        return None
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise ValueError("OCR_DATA_ROOT must be an absolute directory")
    return root


def storage_path(value: str | Path) -> Path:
    path = Path(value)
    root = storage_root()
    if root and any(path.is_relative_to(prefix) for prefix in PREFIXES):
        return root / path
    return path


def logical_path(value: str | Path) -> str:
    """Keep dataset hashes and adapter metadata stable when the storage volume moves."""
    path = Path(value)
    root = storage_root()
    if root and path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    return str(value)


def merge_config(base: dict, overlay: dict) -> dict:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            value = merge_config(base[key], value)
        merged[key] = value
    return merged


def read_config(path: Path, overrides: Sequence[Path] = ()) -> dict:
    """Resolve storage paths in TOML, including nested file maps and source arrays."""
    tracking.load_env()
    raw = tomllib.loads(storage_path(path).read_text(encoding="utf-8"))
    for override in overrides:
        raw = merge_config(raw, tomllib.loads(storage_path(override).read_text(encoding="utf-8")))
    if storage_root() is None:
        return raw

    def resolve(value, field=None):
        if isinstance(value, dict):
            return {
                key: resolve(item, "path" if field == "files" else key)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [resolve(item, field) for item in value]
        if field in PATH_KEYS and isinstance(value, str):
            path = storage_path(value)
            if path != Path(value):
                return path.as_posix()
        return value

    return resolve(raw)

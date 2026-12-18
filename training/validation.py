"""Shared eval schema for stage recipes and standalone suites."""

from dataEngine.tasks import get_task
from evaluation.report import validate_gates
from models.deepseek_ocr.inputs import ImageConfig
from models.deepseek_ocr.loader import ModelConfig

SOURCE_KEYS = {"name", "task", "path", "limit", "max_new_tokens", "image", "root", "splits"}


def validate_eval(raw):
    ModelConfig(**raw["model"])
    ImageConfig(**raw["image"])
    settings = raw["eval"]
    if unknown := set(settings) - {
        "output_dir",
        "report_dir",
        "prompts_dir",
        "no_repeat_ngram_size",
        "seed",
        "sources",
        "gates",
        "split",
        "canaries",
    }:
        raise ValueError(f"unknown eval keys {unknown}")
    validate_gates(settings.get("gates", []))
    names = set()
    for source in settings["sources"]:
        if unknown := set(source) - SOURCE_KEYS:
            raise ValueError(f"unknown eval source keys {unknown}")
        required = {"name", "task", "path", "max_new_tokens"}
        if "report_dir" in settings:
            required.add("limit")
        if get_task(source["task"]).records == "pages":
            required.update({"root", "splits"})
        if not required <= source.keys() or source["name"] in names:
            raise ValueError(f"Missing keys or duplicate eval source {source}")
        names.add(source["name"])
        ImageConfig(**source.get("image", raw["image"]))
    if not set(settings.get("canaries", [])) <= names:
        raise ValueError("Unknown canary source")

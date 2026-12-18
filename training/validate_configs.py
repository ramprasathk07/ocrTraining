"""Validate every checked-in recipe, hardware profile, suite and converter on CPU."""

from pathlib import Path

from dataEngine.sources import CONVERTERS
from dataEngine.storage import read_config
from training.config import grad_accum_steps, load_config
from training.stages import check, load_stages
from training.validation import validate_eval


def main(root=Path("configs")):
    stages = load_stages(root)
    if problems := check(stages):
        raise ValueError(problems)
    profiles = sorted((root / "hardware").glob("*.toml"))
    for profile in profiles:
        allowed = {
            "model": {"attn_implementation"},
            "train": {"gradient_checkpointing", "per_device_batch_size"},
        }
        for section, keys in read_config(profile).items():
            if section not in allowed or set(keys) - allowed[section]:
                raise ValueError(f"{profile} contains recipe settings")
    for path, _ in stages:
        for overrides in [[], *[[p] for p in profiles]]:
            train = load_config(path, overrides).train
            grad_accum_steps(train.global_batch_size, train.per_device_batch_size, 1)
    for experiment in (root / "experiments").glob("1a_*.toml"):
        if experiment.name == "1a_word_control.toml":
            continue
        for profile in profiles:
            for control in [[], [experiment.with_name("1a_word_control.toml")]]:
                cfg = load_config(root / "stage1/1a_printed.toml", [profile, experiment, *control])
                grad_accum_steps(cfg.train.global_batch_size, cfg.train.per_device_batch_size, 1)
    for path in (root / "eval").rglob("*.toml"):
        validate_eval(read_config(path))
    for path in (root / "data").glob("*.toml"):
        for source in read_config(path)["sources"]:
            if source["converter"] not in CONVERTERS:
                raise ValueError(source)
    print(f"{len(stages)} stages x {len(profiles)} overlays, eval and data configs OK")


if __name__ == "__main__":
    main()

"""Inspect Git index paths and bytes, including partially staged files."""

import re
import subprocess
from pathlib import PurePosixPath

SECRET = re.compile(
    rb"(?:wandb_v1_[\w-]{20,}|hf_[a-zA-Z0-9]{30,}|gh[pousr]_[\w]{30,}"
    rb"|sk-[\w-]{30,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)"
)


def forbidden(name):
    p = PurePosixPath(name.lower())
    if p.parts[0] in {
        "outputs",
        "downloads",
        "auth",
        "ckpt_mi300x",
        "wandb",
        "mlruns",
        "mlartifacts",
    } or p.is_relative_to("dataengine/data"):
        return True
    if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
        return True
    if p.suffix in {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".db", ".sqlite", ".stackdump"}:
        return True
    return (
        p.parts[0] == "report"
        and str(p) != "report/readme.md"
        and not p.is_relative_to("report/prompts")
    )


def main():
    paths = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf8").split("\0")
    errors = []
    for name in filter(None, paths):
        if forbidden(name):
            errors.append(f"Forbidden file: {name}")
        elif SECRET.search(subprocess.check_output(["git", "show", ":" + name])):
            errors.append(f"Possible credential: {name}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Git index passed privacy checks")


if __name__ == "__main__":
    main()

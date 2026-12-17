import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import stage1a_sweep as sweep


def test_wandb_identity(tmp_path, monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_LOG_MODEL", "false")
    monkeypatch.setenv("WANDB_PROJECT", "old")
    ids = set()
    for method in sweep.METHODS:
        out = tmp_path / method
        out.mkdir()
        args = SimpleNamespace(project=sweep.PROJECT, worker=method, plan="screen")
        for _ in range(2):
            sweep.start_tracking(args, out, 1234, 1, 1500, 3, SimpleNamespace(param_groups=[]))
            settings = wandb.init.call_args.kwargs
            assert settings["project"] == sweep.PROJECT
            assert settings["name"] == sweep.NAMES[method]
            ids.add(settings["id"])
    assert len(ids) == len(set(sweep.NAMES.values())) == 4


@pytest.mark.parametrize("failed", [False, True])
def test_sequence(tmp_path, monkeypatch, failed):
    gpu = Mock()
    gpu.cuda.device_count.return_value = 1
    gpu.cuda.mem_get_info.return_value = (38 * 2**30, 40 * 2**30)
    monkeypatch.setitem(sys.modules, "torch", gpu)
    monkeypatch.setitem(sys.modules, "bitsandbytes.optim", Mock())
    monkeypatch.setattr("tracking.load_env", lambda: None)
    monkeypatch.setattr(sweep, "prepare_printed", lambda prepare: None)
    monkeypatch.setattr(sys, "argv", ["sweep", "--output", str(tmp_path)])
    calls = []

    def launch(command, check):
        method, step = command[-3], int(command[-1])
        calls.append((method, step))
        if failed and method == "rank":
            return SimpleNamespace(returncode=1)
        folder = Path(tmp_path) / "screen" / method
        folder.mkdir(parents=True, exist_ok=True)
        loss = dict(rank=4, wide=1, selective=3, full=2)[method]
        (folder / f"{step}.json").write_text(json.dumps(dict(method=method, loss=loss)))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(sweep.subprocess, "run", launch)
    if failed:
        with pytest.raises(SystemExit, match="Failed workers"):
            sweep.main()
    else:
        sweep.main()
    assert calls == [(m, 750) for m in sweep.METHODS] + [("wide", 1500), ("full", 1500)]

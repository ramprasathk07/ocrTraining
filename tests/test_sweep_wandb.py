import sys
from unittest.mock import Mock

import pytest
import requests

from scripts import check_sweep_wandb as check


@pytest.fixture
def clients(monkeypatch):
    monkeypatch.setattr(check, "load_env", lambda: None)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    post, wandb = Mock(), Mock()
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    return post, wandb


def test_tunnel_rejected(clients, capsys):
    post, wandb = clients
    post.side_effect = requests.exceptions.ProxyError("407 Proxy Authentication Required secret")
    with pytest.raises(SystemExit, match="HTTP 407") as exc:
        check.check_wandb()
    assert "secret" not in str(exc.value) + capsys.readouterr().out
    wandb.login.assert_not_called()


def test_unauthenticated_probe_then_login(clients):
    post, wandb = clients
    post.return_value.status_code = 401
    check.check_wandb()
    wandb.login.assert_called_once_with(verify=True)


def test_offline(clients, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "offline")
    check.check_wandb()
    clients[0].assert_not_called()
    clients[1].login.assert_not_called()

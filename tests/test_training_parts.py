import contextlib
import inspect
import io
import sys
import types
from pathlib import Path

import pytest
import torch

from models.deepseek_ocr.loader import allow_vision_gradients, silence_model_prints
from models.deepseek_ocr.train_forward import image_features, moe_forward, use_fast_training_forward
from training.__main__ import FinalModelWandbCallback, LossOnBar
from training.config import load_config
from training.inventory import component_of
from training.lora import build_optimizer

FAKE_MODELING = """
import torch

class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)

    def forward(self, x):
        with torch.no_grad():  # the official forward wraps the whole vision path like this
            return torch.cat([self.encoder(x)], dim=0)
"""


def test_vision_gradient_fix_lets_encoder_learn():
    module = types.ModuleType("fake_modeling")
    exec(FAKE_MODELING, module.__dict__)
    sys.modules["fake_modeling"] = module
    outer = types.SimpleNamespace(model=module.Vision())
    x = torch.ones(1, 2)

    assert not outer.model(x).requires_grad  # as shipped: gradients are cut
    allow_vision_gradients(outer)
    outer.model(x).sum().backward()
    assert outer.model.encoder.weight.grad is not None
    with torch.no_grad():  # an outer no_grad (evaluation) still holds
        assert not outer.model(x).requires_grad


def test_model_prints_are_silenced_only_inside_the_model_module(capsys):
    module = types.ModuleType("fake_printing_modeling")
    exec("def forward():\n    print('BASE: ', (1, 256, 1280))\n", module.__dict__)
    sys.modules["fake_printing_modeling"] = module
    inner = type("Inner", (), {"__module__": "fake_printing_modeling"})()  # like model.model
    model = types.SimpleNamespace(model=inner)

    silence_model_prints(model)
    module.forward()
    print("ours")
    assert capsys.readouterr().out == "ours\n"


def test_progress_bar_shows_the_latest_train_and_dev_values():
    from tqdm import tqdm
    from transformers import TrainerControl, TrainerState

    callback = LossOnBar()
    callback.training_bar = tqdm(total=10, file=io.StringIO())
    state, control = TrainerState(), TrainerControl()

    callback.on_log(
        None, state, control, logs={"loss": 0.5, "grad_norm": 1.25, "learning_rate": 1e-4}
    )
    callback.on_log(None, state, control, logs={"eval_loss": 0.75})

    assert callback.training_bar.postfix == "loss=0.5000, lr=1.00e-04, gnorm=1.2500, dev=0.7500"


def test_optimizer_gives_each_lora_group_its_learning_rate():
    cfg = load_config(Path("configs/stage1/1a_printed.toml"))
    model = torch.nn.ModuleDict(
        {"qwen2_model": torch.nn.Linear(2, 2), "layers": torch.nn.Linear(2, 2)}
    )
    optimizer = build_optimizer(model, cfg)
    by_lr = {g["lr"]: {id(p) for p in g["params"]} for g in optimizer.param_groups}
    assert by_lr[1e-4] == {id(p) for p in model["layers"].parameters()}
    assert by_lr[5e-5] == {id(p) for p in model["qwen2_model"].parameters()}


def test_optimizer_refuses_a_group_that_matches_nothing():
    cfg = load_config(Path("configs/stage1/1a_printed.toml"))
    with pytest.raises(ValueError, match="match no trainable parameter"):
        build_optimizer(torch.nn.ModuleDict({"layers": torch.nn.Linear(2, 2)}), cfg)


@pytest.mark.parametrize(
    ("name", "component"),
    [
        ("base_model.model.model.sam_model.net_3.weight", "visual tokenizer (SAM + convs)"),
        (
            "base_model.model.model.qwen2_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight",
            "DeepEncoder V2",
        ),
        ("model.layers.4.self_attn.o_proj.weight", "decoder attention"),
        ("model.layers.4.mlp.experts.9.up_proj.weight", "decoder routed experts"),
        ("model.layers.4.mlp.shared_experts.down_proj.weight", "decoder shared experts"),
        ("model.layers.4.mlp.gate.weight", "decoder router"),
        ("model.layers.0.mlp.gate_proj.weight", "decoder dense MLP (layer 0)"),
        ("model.projector.layers.weight", "projector"),
        ("model.embed_tokens.weight", "embeddings"),
        ("lm_head.weight", "LM head"),
        ("model.view_seperator", "other (norms, separator)"),
    ],
)
def test_component_of(name, component):
    assert component_of(name) == component


def test_wandb_final_model_upload_survives_eval_strategy_steps(repo_tmp, monkeypatch):
    pytest.importorskip("wandb")
    from transformers import TrainerControl, TrainerState, TrainingArguments

    monkeypatch.setenv("WANDB_LOG_MODEL", "checkpoint")
    uploaded = []
    callback = FinalModelWandbCallback()
    callback._initialized = True
    callback._wandb = types.SimpleNamespace(  # stands in for the wandb module: nothing is sent
        summary={},
        Artifact=lambda name, type, metadata: types.SimpleNamespace(
            new_file=lambda name, mode: contextlib.nullcontext(io.BytesIO())
        ),
        run=types.SimpleNamespace(
            id="x", name="x", log_artifact=lambda artifact, aliases: uploaded.append(aliases)
        ),
    )
    args = TrainingArguments(
        output_dir=str(repo_tmp), eval_strategy="steps", report_to=[], use_cpu=True
    )

    callback.on_train_end(args, TrainerState(), TrainerControl(), model=torch.nn.Linear(2, 2))

    assert uploaded == [["final_model"]]
    assert args.eval_strategy == "steps"  # restored for anything that runs after


def _fake_vision_model(calls: list):
    """sam → 2 tokens holding each view's id; encoder identity; projector to width 3."""

    def sam(x):
        calls.append(tuple(x.shape))
        return x[:, 0, 0, :2].unsqueeze(-1)

    core = types.SimpleNamespace(
        sam_model=sam,
        qwen2_model=lambda x: x,
        projector=lambda x: x.expand(-1, -1, 3),
        view_seperator=torch.full((3,), 9.0),
    )
    return types.SimpleNamespace(model=core)


def _view(view_id: float, size: int, n: int = 1) -> torch.Tensor:
    return torch.full((n, 3, size, size), view_id)


def test_batched_image_features_keep_the_official_order_per_sample():
    calls = []
    model = _fake_vision_model(calls)
    tiles = torch.cat([_view(2, 768), _view(3, 768)])
    images = [
        (torch.zeros(1, 3, 1024, 1024), _view(1, 768)),  # word: no tiles
        (tiles, _view(4, 1024)),  # page: two tiles + global view
        (torch.zeros(1, 3, 1024, 1024), _view(5, 1024)),  # line at 1024
    ]

    out = image_features(model, images)

    ids = [f[:, 0].tolist() for f in out]
    assert ids == [[1, 1, 9], [2, 2, 3, 3, 4, 4, 9], [5, 5, 9]]
    assert sorted(calls) == [(2, 3, 1024, 1024), (3, 3, 768, 768)]  # one call per view size


def test_fast_forward_leaves_generation_on_the_official_forward():
    class Official(torch.nn.Module):
        def forward(self, input_ids=None, images_spatial_crop=None, **kwargs):
            return "official"

    model = Official()
    use_fast_training_forward(model)
    # generate() rejects kwargs that are not in forward's signature
    assert "images_spatial_crop" in inspect.signature(model.forward).parameters
    assert model.forward(input_ids=torch.ones(1, 2)) == "official"
    cached = {"labels": torch.ones(1, 2), "past_key_values": ()}  # a generation step
    assert model.forward(input_ids=torch.ones(1, 2), **cached) == "official"


class AddAuxiliaryLoss:  # stands in for the model module's own: moe_forward looks it up there
    apply = staticmethod(lambda y, aux_loss: y)


class _FakeMoE(torch.nn.Module):
    """The attributes moe_forward reads from DeepseekV2MoE: 6 experts, top-2, fixed routing."""

    def __init__(self, topk_idx, topk_weight):
        super().__init__()
        self.experts = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(6))
        self.num_experts_per_tok = 2
        self.config = types.SimpleNamespace(n_shared_experts=None)
        self.gate = lambda hidden: (topk_idx, topk_weight, None)


def test_sorted_moe_matches_the_official_expert_loop():
    torch.manual_seed(0)
    topk_idx = torch.tensor([[0, 3], [3, 5], [0, 1], [5, 3], [2, 0]])  # expert 4 gets nothing
    topk_weight = torch.rand(5, 2)
    moe = _FakeMoE(topk_idx, topk_weight).train()
    x = torch.randn(1, 5, 4, requires_grad=True)

    hidden = x.view(-1, 4).repeat_interleave(2, dim=0)  # the official training branch
    y = torch.empty_like(hidden)
    flat = topk_idx.view(-1)
    for i, expert in enumerate(moe.experts):
        y[flat == i] = expert(hidden[flat == i])
    official = (y.view(5, 2, 4) * topk_weight.unsqueeze(-1)).sum(dim=1).view(1, 5, 4)
    (official_grad,) = torch.autograd.grad(official.sum(), x)

    fast = moe_forward(moe, x)
    (fast_grad,) = torch.autograd.grad(fast.sum(), x)
    torch.testing.assert_close(fast, official)
    torch.testing.assert_close(fast_grad, official_grad)

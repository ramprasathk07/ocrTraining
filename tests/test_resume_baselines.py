import hashlib
import json

import pytest

from scripts import resume_baselines as offline


def test_offline_only_missing_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_DATA_ROOT", str(tmp_path))
    for var in ("TRANSFORMERS_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        monkeypatch.setenv(var, "")
    complete, pending, missing, _ = offline.references()
    complete["scores"] = {"public": {"done": True}, "golden": {"done": True}}
    pending["scores"]["public"] = {"done": True}
    model = pending["model"]
    snapshot = tmp_path / "models--deepseek-ai--DeepSeek-OCR/snapshots" / model["revision"]
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"auto_map":{"AutoModel":"model.Mock"}}')
    for filename in ("tokenizer.json", "tokenizer_config.json", "model.py"):
        (snapshot / filename).touch()
    (snapshot / "model.safetensors.index.json").write_text('{"weight_map":{"a":"shard"}}')
    assert offline.find_cache(model, [tmp_path]) is None
    (snapshot / "shard").touch()
    image = tmp_path / "sample.png"
    image.write_bytes(b"test")
    items = [{"image": str(image)}]
    digest = hashlib.sha256(b'{"image": "sample.png"}test').hexdigest()
    profile = {"n": 1, "digest": digest}
    offline.write(tmp_path / offline.CACHE / f"golden_{digest}.json", items)
    errors = {r["artifact"] + "/golden": "CalledProcessError" for r in (pending, missing)}
    bundle = dict(
        complete=False,
        errors=errors,
        datasets={"golden": profile},
        results=[complete, pending, missing],
    )
    calls = []

    def evaluate(row, folder, suite, *args):
        calls.append((row["artifact"], suite))
        return {"done": True}

    monkeypatch.setattr(offline, "evaluate", evaluate)
    output = tmp_path / "scores.json"
    offline.resume(bundle, output, [tmp_path], check=True)
    assert not output.exists() and calls == []
    with pytest.raises(SystemExit, match="incomplete"):
        offline.resume(bundle, output, [tmp_path], check=False)
    assert calls == [(pending["artifact"], "golden")]
    assert list(bundle["errors"]) == [missing["artifact"] + "/golden"]
    assert json.loads(output.read_text())["results"][0] == complete
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differ"):
        offline.saved_items("golden", profile)

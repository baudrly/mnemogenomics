import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from mnemogenomics.export import (  # noqa: E402
    BundleConfig,
    export_bundle,
    export_onnx,
    export_onnx_with_cache,
    verify_onnx,
)
from mnemogenomics.model import GPT, GPTConfig  # noqa: E402
from mnemogenomics.tokenizer import Tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def model_and_tokenizer():
    torch.manual_seed(0)
    tok = Tokenizer()
    model = GPT(
        GPTConfig(
            block_size=64,
            vocab_size=tok.vocab_size,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=32,
            dropout=0.0,
        )
    ).eval()
    return model, tok


def test_stateless_export_matches_torch(model_and_tokenizer, tmp_path):
    model, _ = model_and_tokenizer
    path = export_onnx(model, tmp_path / "model.onnx")
    assert path.exists()
    report = verify_onnx(model, path)
    assert report["stateless_max_abs_diff"] < 1e-3


def test_cached_export_matches_torch_over_many_steps(model_and_tokenizer, tmp_path):
    model, _ = model_and_tokenizer
    stateless = export_onnx(model, tmp_path / "model.onnx")
    cached = export_onnx_with_cache(model, tmp_path / "model_kv.onnx")
    report = verify_onnx(model, stateless, cached)
    assert report["cached_max_abs_diff"] < 1e-3
    assert report["cached_steps"] == 24


def test_cached_graph_accepts_a_growing_cache(model_and_tokenizer, tmp_path):
    """The exported graph must not have baked in the tracing-time cache length."""
    import onnxruntime as ort

    model, _ = model_and_tokenizer
    path = export_onnx_with_cache(model, tmp_path / "model_kv.onnx")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    cfg = model.config
    past = {
        f"past_{i}_{kind}": np.zeros((1, cfg.n_kv_head, 0, cfg.head_dim), dtype=np.float32)
        for i in range(cfg.n_layer)
        for kind in ("key", "value")
    }
    names = [o.name for o in session.get_outputs()][1:]
    for step in range(7):
        outputs = session.run(
            None,
            {
                "input_ids": np.array([[step + 1]], dtype=np.int64),
                "offset": np.array(step, dtype=np.int64),
                **past,
            },
        )
        assert outputs[0].shape == (1, 1, cfg.vocab_size)
        past = {
            name.replace("present_", "past_"): value
            for name, value in zip(names, outputs[1:])
        }
    # The cache grew by one position per step.
    assert next(iter(past.values())).shape[2] == 7


def test_bundle_contains_everything_the_demo_needs(model_and_tokenizer, tmp_path):
    model, tok = model_and_tokenizer
    out = tmp_path / "bundle"
    manifest = export_bundle(
        model, tok, out, config=BundleConfig(include_cached=True), metrics={"val_loss": 1.23}
    )
    for name in ("model.onnx", "model_kv.onnx", "tokenizer.json", "manifest.json"):
        assert (out / name).exists(), name
    assert manifest["model"]["vocab_size"] == tok.vocab_size
    assert manifest["model"]["n_kv_head"] == 2
    assert manifest["metrics"]["val_loss"] == 1.23
    assert manifest["examples"]
    assert manifest["verification"]["stateless_max_abs_diff"] < 1e-3

    # The manifest on disk matches what was returned.
    on_disk = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk["model"] == manifest["model"]

    # The tokenizer written into the bundle round-trips.
    reloaded = Tokenizer.load(out / "tokenizer.json")
    assert reloaded.vocab == tok.vocab

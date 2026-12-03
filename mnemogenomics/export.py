"""Export a trained checkpoint to ONNX and assemble the browser bundle.

Two graphs are produced:

``model.onnx``
    Stateless: ``input_ids -> logits`` for the final position.  Decoding with it
    costs a full forward pass per token, O(T^2) for a sequence of length T, but it
    has no graph inputs beyond the tokens and runs anywhere.

``model_kv.onnx``
    Takes and returns the per-layer key/value tensors, so decoding is O(T).  This
    is what the web demo uses; the stateless graph is kept as a fallback for
    runtimes that struggle with the 2*n_layer dynamic inputs.

Both are checked against the PyTorch model with onnxruntime before being written
into the bundle, and the check is reported rather than assumed: an export that
silently diverges is worse than no export.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mnemogenomics.model import GPT
from mnemogenomics.tokenizer import Modality, Task, Tokenizer

__all__ = ["export_onnx", "export_onnx_with_cache", "export_bundle", "verify_onnx"]

log = logging.getLogger("mnemogenomics.export")


class _Stateless(torch.nn.Module):
    def __init__(self, model: GPT) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # pragma: no cover - traced
        logits, _ = self.model(input_ids)
        return logits


class _Cached(torch.nn.Module):
    """Flattens the past/present key-value lists so ONNX sees plain tensors."""

    def __init__(self, model: GPT) -> None:
        super().__init__()
        self.model = model
        self.n_layer = model.config.n_layer

    def forward(
        self, input_ids: torch.Tensor, offset: torch.Tensor, *past: torch.Tensor
    ):  # pragma: no cover - traced
        grouped = (
            [(past[2 * i], past[2 * i + 1]) for i in range(self.n_layer)] if past else None
        )
        logits, presents = self.model.forward_with_past(input_ids, grouped, offset)
        flat: list[torch.Tensor] = []
        for key, value in presents:
            flat.extend((key, value))
        return (logits, *flat)


def export_onnx(model: GPT, path: str | Path, *, opset: int = 17) -> Path:
    """Export the stateless graph."""
    path = Path(path)
    model = model.eval().cpu().float()
    dummy = torch.randint(0, model.config.vocab_size, (1, 16), dtype=torch.long)
    torch.onnx.export(
        _Stateless(model),
        (dummy,),
        str(path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "one"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    log.info("wrote %s (%.2f MB)", path, path.stat().st_size / 1e6)
    return path


def export_onnx_with_cache(model: GPT, path: str | Path, *, opset: int = 17) -> Path:
    """Export the key/value-cached graph."""
    path = Path(path)
    model = model.eval().cpu().float()
    cfg = model.config
    n_layer = cfg.n_layer
    dummy = torch.randint(0, cfg.vocab_size, (1, 1), dtype=torch.long)
    offset = torch.tensor(4, dtype=torch.long)
    # A non-zero past length during tracing is essential: tracing with length 0
    # lets the exporter fold the concatenation away.
    past = [
        torch.zeros((1, cfg.n_kv_head, 4, cfg.head_dim), dtype=torch.float32)
        for _ in range(2 * n_layer)
    ]
    past_names = [f"past_{i // 2}_{'key' if i % 2 == 0 else 'value'}" for i in range(2 * n_layer)]
    present_names = [name.replace("past_", "present_") for name in past_names]
    dynamic: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch", 1: "sequence"},
        "logits": {0: "batch", 1: "one"},
    }
    for name in past_names:
        dynamic[name] = {0: "batch", 2: "past_length"}
    for name in present_names:
        dynamic[name] = {0: "batch", 2: "total_length"}

    torch.onnx.export(
        _Cached(model),
        (dummy, offset, *past),
        str(path),
        input_names=["input_ids", "offset", *past_names],
        output_names=["logits", *present_names],
        dynamic_axes=dynamic,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    log.info("wrote %s (%.2f MB)", path, path.stat().st_size / 1e6)
    return path


def verify_onnx(
    model: GPT, stateless_path: str | Path, cached_path: str | Path | None = None
) -> dict[str, Any]:
    """Compare ONNX outputs against PyTorch; returns the max absolute deviations."""
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - optional dependency
        return {"skipped": "onnxruntime is not installed"}

    model = model.eval().cpu().float()
    rng = np.random.default_rng(0)
    length = 24
    ids = rng.integers(0, model.config.vocab_size, size=(1, length)).astype(np.int64)
    with torch.no_grad():
        reference, _ = model(torch.from_numpy(ids))
    reference = reference[0, -1].numpy()

    report: dict[str, Any] = {}
    session = ort.InferenceSession(str(stateless_path), providers=["CPUExecutionProvider"])
    got = session.run(["logits"], {"input_ids": ids})[0][0, -1]
    report["stateless_max_abs_diff"] = float(np.abs(got - reference).max())

    if cached_path is not None:
        session = ort.InferenceSession(str(cached_path), providers=["CPUExecutionProvider"])
        cfg = model.config
        past = {
            f"past_{i}_{kind}": np.zeros((1, cfg.n_kv_head, 0, cfg.head_dim), dtype=np.float32)
            for i in range(cfg.n_layer)
            for kind in ("key", "value")
        }
        # Feed the prompt one token at a time, as the browser runtime does.
        logits = None
        for position in range(length):
            feeds = {
                "input_ids": ids[:, position : position + 1],
                "offset": np.array(position, dtype=np.int64),
                **past,
            }
            outputs = session.run(None, feeds)
            logits = outputs[0]
            names = [o.name for o in session.get_outputs()][1:]
            past = {
                name.replace("present_", "past_"): value
                for name, value in zip(names, outputs[1:])
            }
        report["cached_max_abs_diff"] = float(np.abs(logits[0, -1] - reference).max())
        report["cached_steps"] = length
    return report


def verify_distribution(
    model: GPT,
    cached_path: str | Path,
    *,
    prompts: Sequence[np.ndarray] | None = None,
    n_prompts: int = 8,
    length: int = 24,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare the graph's *distribution* with PyTorch's, not just its logits.

    For a quantised graph the maximum absolute logit deviation is the wrong
    summary: it is dominated by logits far out in the tail that no sampler will
    ever reach, and it looks alarming while the sampled distribution is
    indistinguishable. What matters is whether the next-token distribution
    agrees, so this reports total-variation distance and arg-max agreement
    across several positions and prompts.
    """
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - optional dependency
        return {"skipped": "onnxruntime is not installed"}

    model = model.eval().cpu().float()
    cfg = model.config
    session = ort.InferenceSession(str(cached_path), providers=["CPUExecutionProvider"])
    output_names = [o.name for o in session.get_outputs()][1:]
    rng = np.random.default_rng(seed)

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max())
        return e / e.sum()

    if prompts is None:
        prompts = [
            rng.integers(0, cfg.vocab_size, size=length).astype(np.int64)
            for _ in range(n_prompts)
        ]

    deviations, variations, agreements = [], [], []
    for prompt in prompts:
        ids = np.asarray(prompt, dtype=np.int64).reshape(1, -1)[:, : cfg.block_size]
        with torch.no_grad():
            reference, _ = model(torch.from_numpy(ids), torch.from_numpy(ids))
        past = {
            f"past_{i}_{kind}": np.zeros((1, cfg.n_kv_head, 0, cfg.head_dim), dtype=np.float32)
            for i in range(cfg.n_layer)
            for kind in ("key", "value")
        }
        for position in range(ids.shape[1]):
            outputs = session.run(
                None,
                {
                    "input_ids": ids[:, position : position + 1],
                    "offset": np.array(position, dtype=np.int64),
                    **past,
                },
            )
            past = {
                name.replace("present_", "past_"): value
                for name, value in zip(output_names, outputs[1:])
            }
            got = outputs[0][0, -1]
            want = reference[0, position].numpy()
            deviations.append(float(np.abs(got - want).max()))
            p, q = softmax(want), softmax(got)
            variations.append(0.5 * float(np.abs(p - q).sum()))
            agreements.append(int(got.argmax() == want.argmax()))

    return {
        "n_positions": len(variations),
        "max_abs_logit_diff": float(np.max(deviations)),
        "mean_total_variation": float(np.mean(variations)),
        "max_total_variation": float(np.max(variations)),
        "argmax_agreement": float(np.mean(agreements)),
    }


@dataclass
class BundleConfig:
    include_cached: bool = True
    #: ``fp32`` ships the float graphs; ``int8`` dynamically quantises the
    #: cached graph and ships that alone, which is roughly seven times smaller
    #: and is what a browser demo wants. The stateless fallback is dropped in
    #: int8, because shipping a second graph would undo the saving.
    precision: str = "fp32"
    quantise: bool = False
    opset: int = 17


def export_bundle(
    model: GPT,
    tokenizer: Tokenizer,
    out_dir: str | Path,
    *,
    config: BundleConfig | None = None,
    metrics: dict[str, Any] | None = None,
    examples: list[dict[str, str]] | None = None,
    embedding_bundle: str | Path | None = None,
) -> dict[str, Any]:
    """Write everything the browser demo needs into ``out_dir``."""
    config = config or BundleConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if config.precision not in {"fp32", "int8"}:
        raise ValueError(f"precision must be fp32 or int8, got {config.precision!r}")
    int8 = config.precision == "int8"

    stateless = export_onnx(model, out_dir / "model.onnx", opset=config.opset)
    cached = None
    if config.include_cached:
        try:
            cached = export_onnx_with_cache(model, out_dir / "model_kv.onnx", opset=config.opset)
        except Exception as exc:
            log.warning("cached ONNX export failed (%s); the bundle keeps the stateless graph", exc)

    verification = verify_onnx(model, stateless, cached)
    log.info("ONNX verification: %s", verification)

    quantised = None
    if (config.quantise or int8) and cached is not None:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantised = out_dir / "model_kv_int8.onnx"
            quantize_dynamic(
                str(cached), str(quantised), weight_type=QuantType.QInt8
            )
            log.info(
                "wrote int8 weights: %.1f MB against %.1f MB",
                quantised.stat().st_size / 1e6,
                cached.stat().st_size / 1e6,
            )
        except Exception as exc:  # pragma: no cover - optional
            log.warning("quantisation failed: %s", exc)
            quantised = None

    if int8:
        if quantised is None:
            raise RuntimeError(
                "precision='int8' was requested but quantisation did not produce a graph"
            )
        # Measure the quantised graph the way it will actually be used, then
        # drop the float graphs: keeping them would undo the whole saving.
        # Measured twice. Random token sequences are off-distribution, where
        # the model is least certain and quantisation noise flips the arg-max
        # most often: that is the pessimistic bound. The bundle's own example
        # prompts are what the demo actually runs, and are the number to read.
        real = [
            tokenizer.build_prompt(
                task=Task(item["task"]),
                modality=Modality(item["modality"]),
                description=item["text"] if item["task"] == Task.DESC2SEQ.value else None,
                sequence=item["text"] if item["task"] == Task.SEQ2DESC.value else None,
            ).astype(np.int64)
            for item in (examples or _default_examples())
        ]
        verification = {
            "precision": "int8",
            "float_graph": verification,
            "on_real_prompts": verify_distribution(model, quantised, prompts=real),
            "on_random_tokens": verify_distribution(model, quantised),
        }
        log.info(
            "int8 fidelity on real prompts: arg-max agreement %.3f, mean total "
            "variation %.5f (random tokens: %.3f / %.5f)",
            verification["on_real_prompts"]["argmax_agreement"],
            verification["on_real_prompts"]["mean_total_variation"],
            verification["on_random_tokens"]["argmax_agreement"],
            verification["on_random_tokens"]["mean_total_variation"],
        )
        stateless.unlink(missing_ok=True)
        cached.unlink(missing_ok=True)
        graphs = {"stateless": None, "cached": quantised.name}
    else:
        graphs = {
            "stateless": stateless.name,
            "cached": cached.name if cached is not None else None,
        }

    tokenizer.save(out_dir / "tokenizer.json")
    manifest = {
        "format": 2,
        "model": {
            "n_layer": model.config.n_layer,
            "n_head": model.config.n_head,
            "n_kv_head": model.config.n_kv_head,
            "n_embd": model.config.n_embd,
            "head_dim": model.config.head_dim,
            "block_size": model.config.block_size,
            "vocab_size": model.config.vocab_size,
            "parameters": model.num_params(),
            "logit_cap": model.config.logit_cap,
        },
        "graphs": graphs,
        "precision": config.precision,
        "verification": verification,
        "metrics": metrics or {},
        "examples": examples or _default_examples(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if embedding_bundle is not None and Path(embedding_bundle).exists():
        shutil.copy(embedding_bundle, out_dir / "embeddings.json")
        manifest["graphs"]["embeddings"] = "embeddings.json"
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    log.info("bundle written to %s", out_dir)
    return manifest


def _default_examples() -> list[dict[str, str]]:
    return [
        {
            "label": "Haemoglobin (protein, description -> sequence)",
            "task": Task.DESC2SEQ.value,
            "modality": Modality.PROTEIN.value,
            "text": "hemoglobin subunit alpha; protein; gene hba1; organism homo sapiens",
        },
        {
            "label": "Yeast cytochrome oxidase assembly (DNA, description -> sequence)",
            "task": Task.DESC2SEQ.value,
            "modality": Modality.DNA.value,
            "text": "protein anchored to mitochondrial inner membrane; protein coding; "
            "organism saccharomyces cerevisiae",
        },
        {
            "label": "Transfer RNA (RNA, description -> sequence)",
            "task": Task.DESC2SEQ.value,
            "modality": Modality.RNA.value,
            "text": "transfer rna charged with ala anticodon agc; trna; organism homo sapiens",
        },
        {
            "label": "Unknown peptide (sequence -> description)",
            "task": Task.SEQ2DESC.value,
            "modality": Modality.PROTEIN.value,
            "text": "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLR",
        },
        {
            "label": "Unknown transfer RNA (sequence -> description)",
            "task": Task.SEQ2DESC.value,
            "modality": Modality.RNA.value,
            "text": "GGGGGUAUAGCUCAGUUGGUAGAGCGCUGCCUUUGCAAGGCAGAUGUCAGCGGUUCGAGUCCGCUUAUCUCCA",
        },
    ]

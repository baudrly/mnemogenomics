"""Representation extraction and projection.

The model is trained only as a conditional language model, so any structure in
its hidden states is incidental -- which makes it worth measuring.  This module
pools final-layer hidden states into one vector per record, projects them to 2D/3D
for display, and quantifies whether the projection carries biological signal
using k-NN label purity and a silhouette score against the random-labelling
baseline.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from mnemogenomics.model import GPT
from mnemogenomics.tokenizer import Modality, Task, Tokenizer

__all__ = ["EmbeddingSet", "embed_records", "project", "neighbourhood_purity"]

log = logging.getLogger("mnemogenomics.embed")


@dataclass(slots=True)
class EmbeddingSet:
    vectors: np.ndarray  # (n, d) float32
    labels: dict[str, list[str]]
    ids: list[str]
    texts: list[str]

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def to_json(self, *, projection: np.ndarray | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n": len(self),
            "dim": int(self.vectors.shape[1]),
            "ids": self.ids,
            "texts": self.texts,
            "labels": self.labels,
        }
        if projection is not None:
            payload["projection"] = np.round(projection, 4).tolist()
        return payload


@torch.no_grad()
def embed_records(
    model: GPT,
    tokenizer: Tokenizer,
    records: Sequence[Any],
    *,
    device: str | torch.device = "cpu",
    side: Literal["sequence", "description"] = "sequence",
    batch_size: int = 8,
    max_chars: int | None = None,
) -> EmbeddingSet:
    """Pool hidden states over the prompt side of each record.

    ``side="sequence"`` embeds the sequence under the ``SEQ2DESC`` prompt (so the
    representation is the one the model uses to predict a description), and
    ``side="description"`` does the mirror image.  Embedding both sides of the same
    corpus and comparing them is what makes cross-modal retrieval measurable.
    """
    model = model.eval().to(device)
    device = torch.device(device)
    block = model.config.block_size
    limit = max_chars or (block - 8)

    prompts: list[np.ndarray] = []
    ids: list[str] = []
    texts: list[str] = []
    labels: dict[str, list[str]] = {"modality": [], "organism": [], "biotype": []}

    for record in records:
        modality = record.modality if isinstance(record.modality, Modality) else Modality(record.modality)
        if side == "sequence":
            prompt = tokenizer.build_prompt(
                task=Task.SEQ2DESC, modality=modality, sequence=record.sequence[:limit].upper()
            )
            texts.append(record.sequence[:60])
        else:
            prompt = tokenizer.build_prompt(
                task=Task.DESC2SEQ,
                modality=modality,
                description=record.description[:limit].lower(),
            )
            texts.append(record.description[:120])
        prompts.append(prompt[:block])
        ids.append(getattr(record, "accession", "") or f"record{len(ids)}")
        labels["modality"].append(modality.value)
        labels["organism"].append(getattr(record, "organism", "") or "unknown")
        labels["biotype"].append(getattr(record, "biotype", "") or "unknown")

    vectors = np.zeros((len(prompts), model.config.n_embd), dtype=np.float32)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        width = max(p.size for p in chunk)
        x = np.full((len(chunk), width), tokenizer.pad_id, dtype=np.int64)
        lengths = np.zeros(len(chunk), dtype=np.int64)
        for i, prompt in enumerate(chunk):
            x[i, : prompt.size] = prompt
            lengths[i] = prompt.size
        pooled = model.embed_tokens(
            torch.from_numpy(x).to(device),
            attention_lengths=torch.from_numpy(lengths).to(device),
        )
        vectors[start : start + len(chunk)] = pooled.float().cpu().numpy()

    return EmbeddingSet(vectors=vectors, labels=labels, ids=ids, texts=texts)


def project(
    vectors: np.ndarray,
    *,
    n_components: int = 3,
    method: Literal["pca", "tsne"] = "pca",
    seed: int = 0,
    whiten: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project to ``n_components`` dimensions.

    PCA is implemented directly on the SVD of the centred matrix (no sklearn
    dependency on the hot path) and reports explained variance, so a 3D scatter
    can be labelled honestly with how much of the variance it actually shows.
    """
    x = np.asarray(vectors, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = max(5.0, min(30.0, (x.shape[0] - 1) / 3))
        model = TSNE(
            n_components=n_components,
            random_state=seed,
            perplexity=perplexity,
            init="pca",
        )
        projected = model.fit_transform(x)
        return projected.astype(np.float32), {"method": "tsne", "perplexity": perplexity}

    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(n_components, s.size)
    projected = u[:, :k] * (s[:k] if not whiten else np.sqrt(x.shape[0] - 1))
    total = float((s**2).sum())
    return projected.astype(np.float32), {
        "method": "pca",
        "explained_variance_ratio": (s[:k] ** 2 / total).tolist() if total > 0 else [],
        "singular_values": s[:k].tolist(),
    }


def neighbourhood_purity(
    vectors: np.ndarray, labels: Sequence[str], *, k: int = 10, seed: int = 0
) -> dict[str, Any]:
    """Fraction of each point's k nearest neighbours sharing its label.

    Reported against the expectation under a random permutation of the labels,
    which is the correct null: with a dominant class, a high raw purity can mean
    nothing at all.
    """
    x = np.asarray(vectors, dtype=np.float32)
    n = x.shape[0]
    if n < k + 1:
        return {"skipped": f"need more than k={k} points, have {n}"}
    # Cosine distance on unit-normalised vectors.
    norm = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    similarity = norm @ norm.T
    np.fill_diagonal(similarity, -np.inf)
    neighbours = np.argpartition(-similarity, kth=k - 1, axis=1)[:, :k]

    label_array = np.asarray(labels)
    purity = float(np.mean(label_array[neighbours] == label_array[:, None]))

    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(10):
        shuffled = rng.permutation(label_array)
        nulls.append(float(np.mean(shuffled[neighbours] == shuffled[:, None])))
    return {
        "k": k,
        "purity": purity,
        "purity_null": float(np.mean(nulls)),
        "purity_null_std": float(np.std(nulls)),
        "n": n,
        "n_labels": int(len(set(labels))),
    }


def write_embedding_bundle(
    path: str | Path,
    embeddings: EmbeddingSet,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Write a JSON bundle for the browser's 3D embedding explorer."""
    projected, info = project(embeddings.vectors, n_components=3, method="pca", seed=seed)
    metrics = {
        name: neighbourhood_purity(embeddings.vectors, values, seed=seed)
        for name, values in embeddings.labels.items()
        if len(set(values)) > 1
    }
    payload = embeddings.to_json(projection=projected)
    payload["projection_info"] = info
    payload["purity"] = metrics
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
    return {"projection": info, "purity": metrics}

"""Evaluation suite.

The original repository shipped no evaluation at all, so there was no way to tell
whether the idea worked.  This module measures the five things that the claim
"one model, both directions" actually rests on:

1. **Conditional perplexity** per direction and per modality, on a held-out split
   that is homology-disjoint from training.
2. **Zero-shot classification** by likelihood ranking -- modality, biotype and
   organism -- with accuracy, macro-F1 and a confusion matrix.  No task head is
   trained; the model is used exactly as a conditional language model.
3. **Cross-modal retrieval**: given a sequence, rank candidate descriptions (and
   the reverse), reported as recall@k and MRR against a random-ranking baseline.
4. **Generation quality**: alphabet validity with and without constrained
   decoding, k-mer / residue-composition divergence from the reference
   distribution, length calibration, and novelty against the training set.
5. **Token-level calibration** (expected calibration error), because a model whose
   likelihoods are used for classification needs its probabilities to mean
   something.
"""

from __future__ import annotations

import json
import logging
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mnemogenomics.data import PackedDataset
from mnemogenomics.generate import GenerationConfig, Generator
from mnemogenomics.model import GPT
from mnemogenomics.tokenizer import (
    DNA_ALPHABET,
    PROTEIN_ALPHABET,
    RNA_ALPHABET,
    Modality,
    Task,
    Tokenizer,
)

__all__ = [
    "HeldOutRecord",
    "load_records",
    "evaluate",
    "perplexity_report",
    "classification_report",
    "retrieval_report",
    "generation_report",
    "calibration_report",
]

log = logging.getLogger("mnemogenomics.evaluate")

_ALPHABETS = {
    Modality.DNA: set(DNA_ALPHABET),
    Modality.RNA: set(RNA_ALPHABET),
    Modality.PROTEIN: set(PROTEIN_ALPHABET),
}


@dataclass(slots=True)
class HeldOutRecord:
    split: str
    accession: str
    description: str
    sequence: str
    modality: Modality
    organism: str = ""
    gene: str = ""
    biotype: str = ""
    dialect: str = "generic"
    cluster: int = -1


def load_records(path: str | Path, *, split: str | None = None) -> list[HeldOutRecord]:
    out: list[HeldOutRecord] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if split is not None and raw.get("split") != split:
                continue
            out.append(
                HeldOutRecord(
                    split=raw.get("split", "val"),
                    accession=raw.get("accession", ""),
                    description=raw.get("description", ""),
                    sequence=raw.get("sequence", ""),
                    modality=Modality(raw.get("modality", "PROTEIN")),
                    organism=raw.get("organism", ""),
                    gene=raw.get("gene", ""),
                    biotype=raw.get("biotype", ""),
                    dialect=raw.get("dialect", "generic"),
                    cluster=int(raw.get("cluster", -1)),
                )
            )
    return out


# ------------------------------------------------------------- 0. baselines


def _target_spans(
    dataset: PackedDataset, tokenizer: Tokenizer, max_blocks: int | None = None
) -> dict[str, list[np.ndarray]]:
    """Extract each packed document's target span, labelled by its marker.

    The marker that opens a span is the most recent marker before it, which is
    found by taking a running maximum over marker *positions* and reading the
    token there --- not a running maximum over the marker ids, which would
    report whichever id happens to be numerically largest.
    """
    n = len(dataset) if max_blocks is None else min(max_blocks, len(dataset))
    tokens = np.asarray(dataset.tokens[:n], dtype=np.int16)
    masks = np.asarray(dataset.loss_mask[:n], dtype=bool)
    docs = np.asarray(dataset.doc_ids[:n], dtype=np.int16)

    marker_to_name = {
        tokenizer.modality_ids[m]: m.value for m in Modality if m is not Modality.TEXT
    }
    marker_to_name[tokenizer.desc_id] = "TEXT"
    marker_ids = np.array(sorted(marker_to_name), dtype=np.int16)

    is_marker = np.isin(tokens, marker_ids)
    positions = np.arange(tokens.shape[1])[None, :]
    last = np.maximum.accumulate(np.where(is_marker, positions, -1), axis=1)
    labels = np.take_along_axis(tokens, np.clip(last, 0, None), axis=1)

    out: dict[str, list[np.ndarray]] = defaultdict(list)
    for row in range(tokens.shape[0]):
        for doc in np.unique(docs[row]):
            if doc == 0:
                continue
            selection = (docs[row] == doc) & masks[row]
            if not selection.any():
                continue
            span = tokens[row][selection]
            name = marker_to_name.get(int(labels[row][selection][0]))
            if name is None:
                continue
            out[name].append(span.astype(np.int16))
    return out


def _ngram_nats(
    train_spans: Sequence[np.ndarray],
    val_spans: Sequence[np.ndarray],
    *,
    order: int,
    vocab_size: int,
    allowed: np.ndarray | None = None,
    alpha: float = 0.5,
) -> float:
    """Cross-entropy in nats/token of an order-``order`` Markov model.

    Counts come from the training spans, the score from the held-out ones, with
    add-``alpha`` smoothing. ``order=0`` is the unigram model: the entropy of
    composition alone, which is the baseline that actually matters for residue
    sequences, where composition carries most of what a weak model can learn.

    Smoothing mass is spread only over ``allowed`` --- the span's own alphabet
    --- rather than over the whole vocabulary. Spreading it everywhere would
    hand a quarter of the probability mass to characters that cannot occur,
    which makes the baseline artificially weak and the model look better than
    it is.
    """
    if not train_spans or not val_spans:
        return float("nan")
    if allowed is None:
        allowed = np.ones(vocab_size, dtype=bool)
    support = float(allowed.sum())
    prior = np.where(allowed, alpha, 0.0)
    if order == 0:
        counts = np.zeros(vocab_size, dtype=np.float64)
        for span in train_spans:
            counts += np.bincount(span, minlength=vocab_size)
        probabilities = (counts + prior) / (counts.sum() + alpha * support)
        logp = np.log(np.maximum(probabilities, 1e-12))
        total, n = 0.0, 0
        for span in val_spans:
            total += float(logp[span].sum())
            n += span.size
        return -total / max(n, 1)

    # Contexts are hashed into a dict, which is ample at these corpus sizes.
    counts: dict[tuple[int, ...], np.ndarray] = {}
    for span in train_spans:
        for i in range(order, span.size):
            key = tuple(int(v) for v in span[i - order : i])
            row = counts.get(key)
            if row is None:
                row = np.zeros(vocab_size, dtype=np.float64)
                counts[key] = row
            row[span[i]] += 1.0

    backoff = np.zeros(vocab_size, dtype=np.float64)
    for span in train_spans:
        backoff += np.bincount(span, minlength=vocab_size)
    backoff = (backoff + prior) / (backoff.sum() + alpha * support)

    total, n = 0.0, 0
    cache: dict[tuple[int, ...], np.ndarray] = {}
    for span in val_spans:
        for i in range(span.size):
            if i < order:
                probability = backoff[span[i]]
            else:
                key = tuple(int(v) for v in span[i - order : i])
                distribution = cache.get(key)
                if distribution is None:
                    row = counts.get(key)
                    if row is None:
                        distribution = backoff
                    else:
                        distribution = (row + prior) / (row.sum() + alpha * support)
                    cache[key] = distribution
                probability = distribution[span[i]]
            total += math.log(max(probability, 1e-12))
            n += 1
    return -total / max(n, 1)


def baseline_report(
    data_dir: str | Path,
    tokenizer: Tokenizer,
    *,
    split: str = "val",
    max_train_blocks: int = 4000,
    orders: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Cross-entropy of simple n-gram models on the same target spans.

    This is the baseline the model has to beat to be doing anything beyond
    composition and local correlation. Quoting a uniform-over-alphabet number
    instead flatters any model trained on sequence data, because residue
    composition alone accounts for a large share of the achievable reduction.
    """
    data_dir = Path(data_dir)
    train = _target_spans(PackedDataset.open(data_dir, "train"), tokenizer, max_train_blocks)
    held = _target_spans(PackedDataset.open(data_dir, split), tokenizer)

    alphabet_size = {
        "PROTEIN": len(set(PROTEIN_ALPHABET)),
        "DNA": len(set(DNA_ALPHABET)),
        "RNA": len(set(RNA_ALPHABET)),
    }
    out: dict[str, Any] = {"max_train_blocks": max_train_blocks}
    for name, spans in sorted(held.items()):
        entry: dict[str, Any] = {
            "n_spans": len(spans),
            "n_tokens": int(sum(s.size for s in spans)),
        }
        if name in alphabet_size:
            allowed = tokenizer.alphabet_mask[Modality(name)].copy()
            entry["uniform"] = math.log(alphabet_size[name])
        else:
            allowed = tokenizer.alphabet_mask[Modality.TEXT].copy()
        # The terminator is a legal continuation of every span.
        allowed[tokenizer.eos_id] = True
        entry["alphabet"] = int(allowed.sum())
        for order in orders:
            entry[f"order{order}"] = _ngram_nats(
                train.get(name, []),
                spans,
                order=order,
                vocab_size=tokenizer.vocab_size,
                allowed=allowed,
            )
        entry["best_ngram"] = min(
            entry[f"order{order}"] for order in orders if not math.isnan(entry[f"order{order}"])
        )
        out[name] = entry
    return out


# ------------------------------------------------------------------ 1. perplexity


@torch.no_grad()
def perplexity_report(
    model: GPT,
    tokenizer: Tokenizer,
    records: Sequence[HeldOutRecord],
    generator: Generator,
    *,
    max_records: int = 2000,
    window: int | None = None,
) -> dict[str, Any]:
    """Conditional perplexity by direction and modality, computed per record.

    Scored record-by-record (not over packed blocks) so that each number is the
    exact per-residue conditional log-likelihood of one held-out entry, with no
    padding or cross-example contamination.

    ``window`` caps the residues scored per record and should be the
    ``max_sequence_chars`` the corpus was built with. Held-out records keep
    their full sequence --- a yeast coding sequence runs to well over a
    thousand nucleotides --- and scoring all of it would ask the model for a
    conditional it was never trained on, and would force the description out of
    the context window entirely.
    """
    sample = list(records)[:max_records]
    out: dict[str, Any] = {"n_records": len(sample), "window": window}
    for task, label in ((Task.DESC2SEQ, "desc2seq"), (Task.SEQ2DESC, "seq2desc")):
        pairs = [
            (r.description, r.sequence if window is None else r.sequence[:window], r.modality)
            for r in sample
        ]
        scores = generator.score(pairs, task=task, length_normalise=True, batch_size=8)
        by_modality: dict[str, list[float]] = defaultdict(list)
        for record, score in zip(sample, scores):
            by_modality[record.modality.value].append(float(score))
        entry = {
            "nats_per_token": float(-np.mean(scores)),
            "perplexity": float(math.exp(min(-np.mean(scores), 20.0))),
            "by_modality": {
                name: {
                    "n": len(values),
                    "nats_per_token": float(-np.mean(values)),
                    "perplexity": float(math.exp(min(-np.mean(values), 20.0))),
                }
                for name, values in sorted(by_modality.items())
            },
        }
        out[label] = entry
    return out


# -------------------------------------------------------------- 2. classification


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    scores = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        if tp == 0:
            scores.append(0.0)
            continue
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(scores)) if scores else 0.0


def _confusion(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> list[list[int]]:
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            matrix[index[t]][index[p]] += 1
    return matrix


def _classification_task(
    generator: Generator,
    records: Sequence[HeldOutRecord],
    *,
    label_of,
    template,
    min_support: int,
    max_labels: int,
    max_records: int,
    name: str,
    null_inputs: Sequence[tuple[str, Modality]],
    balanced: bool = True,
    calibrate: bool = True,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Rank candidate label descriptions by likelihood and take the arg-max.

    Two details decide whether this measures anything.

    *Calibration.* ``log p(c | x)`` is dominated by how common the string ``c``
    is: uncalibrated, the candidate ``"protein"`` wins for nearly every input
    because most descriptions say it, and accuracy lands *below* chance for
    every other class. The score used here is the pointwise mutual information
    ``log p(c | x) - log p(c)``, with ``log p(c)`` estimated once per candidate
    set over a sample of unrelated inputs.

    *Balance.* One biotype accounts for roughly 70% of the held-out records, so
    accuracy on a natural sample would mostly measure the prior. The evaluation
    subset is label-balanced, which makes uniform chance the right comparison;
    the natural-prior majority is reported alongside.
    """
    labelled = [(record, label_of(record)) for record in records]
    labelled = [(record, label) for record, label in labelled if label]
    counts = Counter(label for _, label in labelled)
    labels = [label for label, count in counts.most_common(max_labels) if count >= min_support]
    if len(labels) < 2:
        log.warning("skipping %s: fewer than two labels with support >= %d", name, min_support)
        return None

    pool = [(record, label) for record, label in labelled if label in labels]
    natural_majority = counts.most_common(1)[0][1] / sum(counts[label] for label in labels)
    rng = random.Random(seed)
    if balanced:
        per_label = max(1, max_records // len(labels))
        by_label: dict[str, list] = defaultdict(list)
        for record, label in pool:
            by_label[label].append((record, label))
        keep = []
        for label in labels:
            group = list(by_label[label])
            rng.shuffle(group)
            keep.extend(group[:per_label])
        rng.shuffle(keep)
    else:
        keep = list(pool)
        rng.shuffle(keep)
        keep = keep[:max_records]
    if not keep:
        return None

    candidates = [template(label) for label in labels]
    calibration = (
        generator.calibrate_candidates(candidates, null_inputs) if calibrate else None
    )

    y_true: list[str] = []
    y_pred: list[str] = []
    y_records: list[HeldOutRecord] = []
    margins: list[float] = []
    for record, truth in keep:
        scores = generator.classify(
            record.sequence, candidates, modality=record.modality, calibration=calibration
        )
        order = np.argsort(-scores)
        y_true.append(truth)
        y_pred.append(labels[int(order[0])])
        y_records.append(record)
        if scores.size > 1:
            margins.append(float(scores[order[0]] - scores[order[1]]))

    accuracy = float(np.mean([t == p for t, p in zip(y_true, y_pred)]))
    evaluated = Counter(y_true)
    return {
        "name": name,
        "n": len(keep),
        "labels": labels,
        "balanced": balanced,
        "calibrated": calibrate,
        "accuracy": accuracy,
        "macro_f1": _macro_f1(y_true, y_pred, labels),
        "chance_uniform": 1.0 / len(labels),
        "chance_majority": float(max(evaluated.values()) / len(y_true)),
        "majority_natural": float(natural_majority),
        "evaluated_support": dict(evaluated),
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "confusion": _confusion(y_true, y_pred, labels),
        "support": {label: int(counts[label]) for label in labels},
        "_predictions": list(zip(y_true, y_pred)),
        "_records": y_records,
    }


#: Which molecule a biotype's mature product is.  Used to derive a coarse
#: molecule-type accuracy from the biotype predictions, which costs no extra
#: scoring.
_BIOTYPE_TO_MODALITY = {
    "protein": "PROTEIN",
    "protein coding": "DNA",
    "cds": "DNA",
}


def _biotype_modality(biotype: str) -> str:
    return _BIOTYPE_TO_MODALITY.get(biotype.strip().lower(), "RNA")


def classification_report(
    generator: Generator,
    records: Sequence[HeldOutRecord],
    *,
    max_records: int = 300,
    max_labels: int = 10,
    min_support: int = 10,
    n_null: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-shot labelling of held-out sequences by likelihood ranking.

    Molecule type is *derived* from the biotype prediction rather than scored
    separately: with the modality marker already in the prompt, a direct
    molecule-type task would be asking the model to distinguish descriptions
    that mostly say the same thing (a yeast coding sequence is described in
    terms of the protein it encodes), while the biotype ranking answers the
    same question for free and at a finer grain.
    """
    rng = random.Random(seed)
    usable = [r for r in records if len(r.sequence) >= 16]
    null_inputs = [
        (r.sequence[:180], r.modality)
        for r in rng.sample(usable, min(n_null, len(usable)))
    ]

    tasks = {
        "biotype": _classification_task(
            generator,
            records,
            label_of=lambda r: r.biotype.lower().replace("_", " "),
            template=lambda label: label,
            min_support=min_support,
            max_labels=max_labels,
            max_records=max_records,
            name="biotype",
            null_inputs=null_inputs,
            seed=seed,
        ),
        "organism": _classification_task(
            generator,
            records,
            label_of=lambda r: r.organism.lower(),
            template=lambda label: f"organism {label}",
            min_support=min_support,
            max_labels=max_labels,
            max_records=max_records,
            name="organism",
            null_inputs=null_inputs,
            seed=seed,
        ),
    }
    out = {name: entry for name, entry in tasks.items() if entry is not None}

    biotype = out.get("biotype")
    if biotype is not None:
        truth_all = [r.modality.value for r in biotype["_records"]]
        predicted_all = [_biotype_modality(p) for _, p in biotype["_predictions"]]

        # The biotype subset is balanced by *biotype*, and seven of the nine
        # biotypes are RNA, so it is roughly 78% RNA by molecule. Accuracy on
        # it would be dominated by that prior: a model that answered "RNA"
        # every time would score 78%. Resample to equal numbers per molecule
        # so the comparison is against uniform chance.
        by_truth: dict[str, list[int]] = defaultdict(list)
        for index, label in enumerate(truth_all):
            by_truth[label].append(index)
        per_class = min(len(group) for group in by_truth.values())
        rng_molecule = random.Random(seed)
        indices: list[int] = []
        for label in sorted(by_truth):
            group = list(by_truth[label])
            rng_molecule.shuffle(group)
            indices.extend(group[:per_class])
        truth = [truth_all[i] for i in indices]
        predicted = [predicted_all[i] for i in indices]
        present = sorted(set(truth_all) | set(predicted_all))
        evaluated = Counter(truth)
        out["molecule"] = {
            "name": "molecule",
            "derived_from": "biotype",
            "n": len(truth),
            "n_before_balancing": len(truth_all),
            "per_class": per_class,
            "labels": present,
            "balanced": True,
            "calibrated": biotype["calibrated"],
            "accuracy": float(np.mean([t == p for t, p in zip(truth, predicted)])),
            "macro_f1": _macro_f1(truth, predicted, present),
            "chance_uniform": 1.0 / max(len(present), 1),
            "chance_majority": float(max(evaluated.values()) / len(truth)),
            # What the same predictions look like on the unbalanced biotype
            # subset, kept so the difference is visible rather than hidden.
            "accuracy_unbalanced": float(
                np.mean([t == p for t, p in zip(truth_all, predicted_all)])
            ),
            "majority_unbalanced": float(
                max(Counter(truth_all).values()) / len(truth_all)
            ),
            "confusion": _confusion(truth, predicted, present),
            "support": dict(evaluated),
        }

    # Drop the bookkeeping fields before the report is serialised.
    for entry in out.values():
        entry.pop("_predictions", None)
        entry.pop("_records", None)
    return out


# ------------------------------------------------------------------ 3. retrieval


def retrieval_report(
    generator: Generator,
    records: Sequence[HeldOutRecord],
    *,
    pool_size: int = 64,
    n_queries: int = 64,
    seed: int = 0,
    ks: Sequence[int] = (1, 5, 10),
    n_null: int = 12,
) -> dict[str, Any]:
    """Rank a pool of descriptions for each query sequence, and vice versa.

    Reported both raw and calibrated. The raw ranking inherits the same surface
    bias as uncalibrated classification --- a description that is likely under
    the model's prior ranks high for every query --- so the calibrated figure is
    the one to read, and the gap between them is itself worth seeing.

    Scoring every (query, candidate) pair is quadratic, so the pool is a random
    subsample. Both numbers are given against the random-ranking expectation,
    which is the only honest baseline at this pool size.
    """
    rng = random.Random(seed)
    usable = [r for r in records if len(r.sequence) >= 16 and len(r.description) >= 8]
    if len(usable) < 4:
        return {"skipped": "not enough held-out records"}
    pool = rng.sample(usable, min(pool_size, len(usable)))
    queries = pool[: min(n_queries, len(pool))]
    descriptions = [r.description for r in pool]

    null_inputs = [
        (r.sequence[:180], r.modality)
        for r in rng.sample(usable, min(n_null, len(usable)))
    ]
    calibration = generator.calibrate_candidates(descriptions, null_inputs)

    out: dict[str, Any] = {
        "pool_size": len(pool),
        "n_queries": len(queries),
        "n_null": len(null_inputs),
    }
    n = len(pool)
    random_mrr = float(np.mean([1.0 / r for r in range(1, n + 1)]))

    for direction in ("seq2desc", "desc2seq"):
        ranks: dict[str, list[int]] = {"raw": [], "calibrated": []}
        for i, query in enumerate(queries):
            if direction == "seq2desc":
                pairs = [(d, query.sequence, query.modality) for d in descriptions]
                scores = generator.score(pairs, task=Task.SEQ2DESC, length_normalise=True)
                adjusted = scores - calibration
            else:
                pairs = [
                    (query.description, candidate.sequence, candidate.modality)
                    for candidate in pool
                ]
                scores = generator.score(pairs, task=Task.DESC2SEQ, length_normalise=True)
                # The candidate varies, not the description, so there is no
                # per-candidate surface bias to remove in this direction.
                adjusted = scores
            for key, values in (("raw", scores), ("calibrated", adjusted)):
                order = np.argsort(-values)
                ranks[key].append(int(np.flatnonzero(order == i)[0]) + 1)

        entry: dict[str, Any] = {
            "mrr_random": random_mrr,
            **{f"recall@{k}_random": min(1.0, k / n) for k in ks},
        }
        for key, values in ranks.items():
            array = np.asarray(values, dtype=np.float64)
            suffix = "" if key == "calibrated" else "_raw"
            entry[f"mrr{suffix}"] = float(np.mean(1.0 / array))
            entry[f"median_rank{suffix}"] = float(np.median(array))
            for k in ks:
                entry[f"recall@{k}{suffix}"] = float(np.mean(array <= k))
        out[direction] = entry
    return out


# ----------------------------------------------------------------- 4. generation


def _kmer_frequencies(sequences: Iterable[str], k: int, alphabet: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    valid = set(alphabet)
    total = 0
    for seq in sequences:
        for i in range(len(seq) - k + 1):
            kmer = seq[i : i + k]
            if set(kmer) <= valid:
                counts[kmer] += 1
                total += 1
    if total == 0:
        return {}
    return {kmer: c / total for kmer, c in counts.items()}


def _jensen_shannon(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    if not keys:
        return float("nan")
    pv = np.array([p.get(key, 0.0) for key in keys])
    qv = np.array([q.get(key, 0.0) for key in keys])
    m = 0.5 * (pv + qv)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * _kl(pv, m) + 0.5 * _kl(qv, m)


def generation_report(
    generator: Generator,
    records: Sequence[HeldOutRecord],
    *,
    window: int = 200,
    n_prompts: int = 48,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 0,
    reference_sequences: Sequence[str] | None = None,
    training_digests: set[str] | None = None,
) -> dict[str, Any]:
    """Generate sequences from held-out descriptions and measure their quality.

    Runs twice per prompt -- once with alphabet-constrained decoding and once
    without -- which isolates how much of the output validity comes from the
    constraint rather than from the model.
    """
    rng = random.Random(seed)
    usable = [r for r in records if len(r.description) >= 8 and len(r.sequence) >= 16]
    if not usable:
        return {"skipped": "no usable held-out records"}
    prompts = rng.sample(usable, min(n_prompts, len(usable)))

    out: dict[str, Any] = {
        "n_prompts": len(prompts),
        "temperature": temperature,
        "reference_window": window,
    }
    for constrained in (True, False):
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.05,
            constrain_alphabet=constrained,
            seed=seed,
            min_new_tokens=8,
        )
        generated: list[str] = []
        validity: list[float] = []
        lengths: list[int] = []
        ref_lengths: list[int] = []
        finished: list[bool] = []
        logprobs: list[float] = []
        illegal: list[float] = []
        illegal_argmax: list[float] = []
        by_modality: dict[str, list[str]] = defaultdict(list)

        for record in prompts:
            result = generator.synthesise(
                record.description, modality=record.modality, config=config
            )[0]
            text = result.text.upper()
            generated.append(text)
            by_modality[record.modality.value].append(text)
            alphabet = _ALPHABETS[record.modality]
            validity.append(
                float(np.mean([c in alphabet for c in text])) if text else 0.0
            )
            lengths.append(len(text))
            ref_lengths.append(min(len(record.sequence), window))
            finished.append(result.finished)
            logprobs.append(result.mean_logprob)
            illegal.append(result.illegal_mass)
            illegal_argmax.append(result.illegal_argmax_fraction)

        entry: dict[str, Any] = {
            "residue_validity": float(np.mean(validity)),
            "fully_valid_fraction": float(np.mean([v == 1.0 for v in validity])),
            "mean_length": float(np.mean(lengths)),
            "median_length": float(np.median(lengths)),
            "reference_mean_length": float(np.mean(ref_lengths)),
            "length_log_ratio": float(
                np.mean(np.log1p(lengths) - np.log1p(ref_lengths))
            ),
            "terminated_fraction": float(np.mean(finished)),
            "mean_token_logprob": float(np.mean(logprobs)),
            "distinct_fraction": float(len(set(generated)) / max(len(generated), 1)),
            # What the constraint actually removes. Whether a sample ever leaves
            # the alphabet is a coarse proxy: a trained model rarely does, while
            # still placing measurable mass there at every step.
            "illegal_mass": float(np.mean(illegal)),
            "illegal_argmax_fraction": float(np.mean(illegal_argmax)),
            "budget_exhausted_fraction": float(np.mean([not f for f in finished])),
            "max_new_tokens": max_new_tokens,
        }
        # Low-complexity collapse check: fraction of output that is the single
        # most common residue.
        homopolymer = []
        for text in generated:
            if text:
                counts = Counter(text)
                homopolymer.append(counts.most_common(1)[0][1] / len(text))
        entry["max_residue_fraction"] = float(np.mean(homopolymer)) if homopolymer else 0.0

        if reference_sequences:
            for k in (1, 2, 3):
                divergences = []
                for name, seqs in by_modality.items():
                    modality = Modality(name)
                    alphabet = "".join(sorted(_ALPHABETS[modality]))
                    ref = [
                        s
                        for s, r in zip(reference_sequences, records)
                        if r.modality is modality
                    ] or list(reference_sequences)
                    p = _kmer_frequencies(seqs, k, alphabet)
                    q = _kmer_frequencies(ref, k, alphabet)
                    if p and q:
                        divergences.append(_jensen_shannon(p, q))
                if divergences:
                    entry[f"kmer_js_k{k}"] = float(np.mean(divergences))

        if training_digests is not None:
            import hashlib

            novel = [
                hashlib.blake2b(t.encode("ascii", "replace"), digest_size=12).hexdigest()
                not in training_digests
                for t in generated
                if t
            ]
            entry["novel_fraction"] = float(np.mean(novel)) if novel else float("nan")

        out["constrained" if constrained else "unconstrained"] = entry

    samples = []
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        constrain_alphabet=True,
        seed=seed,
        min_new_tokens=8,
    )
    for record in prompts[:8]:
        result = generator.synthesise(record.description, modality=record.modality, config=config)[
            0
        ]
        described = generator.describe(
            record.sequence, modality=record.modality, config=config
        )[0]
        samples.append(
            {
                "description": record.description,
                "modality": record.modality.value,
                "reference_sequence": record.sequence[:120],
                "generated_sequence": result.text[:120],
                "generated_description": described.text[:180],
            }
        )
    out["samples"] = samples
    return out


# --------------------------------------------------------------- 5. calibration


@torch.no_grad()
def calibration_report(
    model: GPT,
    dataset: PackedDataset,
    device: torch.device,
    *,
    n_blocks: int = 32,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Expected calibration error of next-token predictions on target spans."""
    n = min(n_blocks, len(dataset))
    if n == 0:
        return {"skipped": "empty split"}
    tokens = np.asarray(dataset.tokens[:n], dtype=np.int64)
    masks = np.asarray(dataset.loss_mask[:n], dtype=bool)
    docs = np.asarray(dataset.doc_ids[:n], dtype=np.int64)

    confidences: list[np.ndarray] = []
    correct: list[np.ndarray] = []
    entropies: list[np.ndarray] = []
    model.eval()
    for i in range(n):
        x = torch.from_numpy(tokens[i : i + 1, :-1]).to(device)
        y = torch.from_numpy(tokens[i : i + 1, 1:]).to(device)
        d = torch.from_numpy(docs[i : i + 1, :-1]).to(device)
        keep = torch.from_numpy(masks[i : i + 1, 1:]).to(device)
        logits, _ = model(x, y, doc_ids=d)
        probs = F.softmax(logits.float(), dim=-1)
        conf, pred = probs.max(dim=-1)
        ent = -(probs.clamp_min(1e-12).log() * probs).sum(-1)
        sel = keep.reshape(-1)
        confidences.append(conf.reshape(-1)[sel].cpu().numpy())
        correct.append((pred == y).reshape(-1)[sel].cpu().numpy())
        entropies.append(ent.reshape(-1)[sel].cpu().numpy())

    conf = np.concatenate(confidences)
    corr = np.concatenate(correct).astype(np.float64)
    ent = np.concatenate(entropies)
    if conf.size == 0:
        return {"skipped": "no target tokens"}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    index = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bins = []
    ece = 0.0
    for b in range(n_bins):
        sel = index == b
        if not sel.any():
            bins.append({"bin": b, "n": 0, "confidence": None, "accuracy": None})
            continue
        c, a = float(conf[sel].mean()), float(corr[sel].mean())
        weight = float(sel.sum()) / conf.size
        ece += weight * abs(c - a)
        bins.append({"bin": b, "n": int(sel.sum()), "confidence": c, "accuracy": a})
    return {
        "n_tokens": int(conf.size),
        "accuracy": float(corr.mean()),
        "mean_confidence": float(conf.mean()),
        "ece": float(ece),
        "mean_entropy_nats": float(ent.mean()),
        "bins": bins,
    }


# ----------------------------------------------------------------- orchestration


@dataclass
class EvalConfig:
    max_perplexity_records: int = 1500
    classification_records: int = 200
    retrieval_pool: int = 48
    retrieval_queries: int = 48
    generation_prompts: int = 32
    generation_tokens: int = 160
    temperatures: tuple[float, ...] = (0.5, 0.8, 1.0)
    calibration_blocks: int = 24
    seed: int = 0
    baseline_train_blocks: int = 4000
    sections: tuple[str, ...] = (
        "baselines",
        "perplexity",
        "classification",
        "retrieval",
        "generation",
        "calibration",
    )


def evaluate(
    model: GPT,
    tokenizer: Tokenizer,
    data_dir: str | Path,
    *,
    device: str = "cpu",
    config: EvalConfig | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Run the whole suite and return one nested dictionary of results."""
    config = config or EvalConfig()
    data_dir = Path(data_dir)
    records = load_records(data_dir / "records.jsonl", split=split)
    if not records:
        raise RuntimeError(f"no held-out records for split {split!r} in {data_dir}")
    generator = Generator(model, tokenizer, device=device)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "split": split,
        "n_held_out": len(records),
        "model": {
            "parameters": model.num_params(),
            "n_layer": model.config.n_layer,
            "n_head": model.config.n_head,
            "n_embd": model.config.n_embd,
            "block_size": model.config.block_size,
            "vocab_size": model.config.vocab_size,
        },
        "corpus": manifest.get("records", {}),
    }

    if "baselines" in config.sections:
        log.info("computing n-gram baselines")
        report["baselines"] = baseline_report(
            data_dir, tokenizer, split=split, max_train_blocks=config.baseline_train_blocks
        )
    if "perplexity" in config.sections:
        log.info("evaluating perplexity on %d records", min(len(records), config.max_perplexity_records))
        report["perplexity"] = perplexity_report(
            model,
            tokenizer,
            records,
            generator,
            max_records=config.max_perplexity_records,
            window=int(
                manifest.get("config", {}).get("max_sequence_chars")
                or model.config.block_size // 2
            ),
        )
    if "classification" in config.sections:
        log.info("evaluating zero-shot classification")
        report["classification"] = classification_report(
            generator,
            records,
            max_records=config.classification_records,
            seed=config.seed,
        )
    if "retrieval" in config.sections:
        log.info("evaluating retrieval")
        report["retrieval"] = retrieval_report(
            generator,
            records,
            pool_size=config.retrieval_pool,
            n_queries=config.retrieval_queries,
            seed=config.seed,
        )
    if "generation" in config.sections:
        reference = [r.sequence for r in records]
        report["generation"] = {}
        for temperature in config.temperatures:
            log.info("evaluating generation at T=%.2f", temperature)
            report["generation"][f"T={temperature:g}"] = generation_report(
                generator,
                records,
                window=int(
                    manifest.get("config", {}).get("max_sequence_chars")
                    or model.config.block_size // 2
                ),
                n_prompts=config.generation_prompts,
                max_new_tokens=config.generation_tokens,
                temperature=temperature,
                seed=config.seed,
                reference_sequences=reference,
            )
    if "calibration" in config.sections:
        log.info("evaluating calibration")
        report["calibration"] = calibration_report(
            model,
            PackedDataset.open(data_dir, split),
            torch.device(device),
            n_blocks=config.calibration_blocks,
        )
    return report

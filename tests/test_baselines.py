"""Tests for the n-gram baselines.

These numbers are the yardstick the model is measured against in the paper, so
they need to be right in their own terms: the span extraction has to recover
exactly the scored tokens, and the n-gram estimator has to agree with a
hand-computed cross-entropy.
"""

import math

import numpy as np
import pytest

from mnemogenomics.data import BuildConfig, PackedDataset, build_dataset
from mnemogenomics.evaluate import _ngram_nats, _target_spans, baseline_report
from mnemogenomics.tokenizer import Modality, Task, Tokenizer
from tests.test_data import _pseudo_sequence, _write_fasta


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("baseline-corpus")
    entries = []
    for i in range(80):
        entries.append(
            (
                f"sp|P{i:05d}|T{i}_HUMAN Test protein {i} OS=Homo sapiens OX=9606 "
                f"GN=T{i} PE=1 SV=1",
                _pseudo_sequence("ACDEFGHIKLMNPQRSTVWY", 70 + (i % 30), 10_000 + i),
            )
        )
    for i in range(40):
        entries.append(
            (
                f"Y{i:03d}W_mRNA cds chromosome:R64-1-1:II:1:2:1 gene:Y{i:03d}W "
                f"gene_biotype:protein_coding transcript_biotype:protein_coding "
                f"gene_symbol:G{i} description:Test gene product {i}",
                _pseudo_sequence("ACGT", 70 + (i % 25), 20_000 + i),
            )
        )
    path = _write_fasta(tmp / "mixed.fa", entries)
    out = tmp / "corpus"
    build_dataset(
        [path],
        out,
        BuildConfig(
            block_size=256,
            max_sequence_chars=100,
            val_fraction=0.2,
            test_fraction=0.0,
            seed=5,
        ),
    )
    return out


def test_target_spans_recover_exactly_the_scored_tokens(corpus):
    tokenizer = Tokenizer.load(corpus / "tokenizer.json")
    dataset = PackedDataset.open(corpus, "train")
    spans = _target_spans(dataset, tokenizer)

    assert set(spans) <= {"PROTEIN", "DNA", "RNA", "TEXT"}
    assert "TEXT" in spans and ("PROTEIN" in spans or "DNA" in spans)

    # The number of extracted tokens equals the number of masked positions.
    extracted = sum(span.size for group in spans.values() for span in group)
    assert extracted == int(np.asarray(dataset.loss_mask).sum())

    # Every span ends with the terminator and holds only legal characters.
    for name, group in spans.items():
        modality = Modality(name)
        legal = tokenizer.alphabet_mask[modality].copy()
        legal[tokenizer.eos_id] = True
        for span in group:
            assert span[-1] == tokenizer.eos_id
            assert legal[span].all(), f"{name} span contains an out-of-alphabet token"


def test_spans_are_labelled_by_the_most_recent_marker(corpus):
    """A running maximum over marker *ids* would mislabel; over positions it does not."""
    tokenizer = Tokenizer.load(corpus / "tokenizer.json")
    spans = _target_spans(PackedDataset.open(corpus, "train"), tokenizer)
    # Description targets are lower-case text; they must not be filed under a
    # modality just because PROTEIN happens to have the largest marker id.
    for span in spans["TEXT"]:
        decoded = tokenizer.decode(span[:-1])
        assert decoded == decoded.lower()
    for span in spans.get("PROTEIN", []):
        decoded = tokenizer.decode(span[:-1])
        assert decoded == decoded.upper()


def test_unigram_matches_a_hand_computed_cross_entropy():
    vocab = 8
    allowed = np.zeros(vocab, dtype=bool)
    allowed[:4] = True
    train = [np.array([0, 0, 1, 2], dtype=np.int16)]
    val = [np.array([0, 1], dtype=np.int16)]
    alpha = 0.5
    counts = np.array([2, 1, 1, 0], dtype=float)
    probabilities = (counts + alpha) / (counts.sum() + alpha * 4)
    expected = -(math.log(probabilities[0]) + math.log(probabilities[1])) / 2
    got = _ngram_nats(train, val, order=0, vocab_size=vocab, allowed=allowed, alpha=alpha)
    assert got == pytest.approx(expected, abs=1e-9)


def test_smoothing_spread_over_the_whole_vocabulary_weakens_the_baseline():
    """Restricting the smoothing mass to the span's alphabet is what makes it fair."""
    vocab = 64
    allowed = np.zeros(vocab, dtype=bool)
    allowed[:4] = True
    rng = np.random.default_rng(0)
    train = [rng.integers(0, 4, size=400).astype(np.int16)]
    val = [rng.integers(0, 4, size=200).astype(np.int16)]
    restricted = _ngram_nats(train, val, order=0, vocab_size=vocab, allowed=allowed)
    spread = _ngram_nats(train, val, order=0, vocab_size=vocab, allowed=None)
    assert restricted < spread, "an unrestricted baseline is artificially weak"


def test_a_predictable_sequence_has_low_order_one_entropy():
    pattern = np.array([0, 1, 2, 3] * 50, dtype=np.int16)
    allowed = np.zeros(8, dtype=bool)
    allowed[:4] = True
    unigram = _ngram_nats([pattern], [pattern], order=0, vocab_size=8, allowed=allowed)
    bigram = _ngram_nats([pattern], [pattern], order=1, vocab_size=8, allowed=allowed)
    assert unigram == pytest.approx(math.log(4), abs=0.05)
    assert bigram < 0.3, "a deterministic cycle should be nearly free under order 1"


def test_empty_inputs_are_nan_not_a_crash():
    assert math.isnan(_ngram_nats([], [np.array([0])], order=0, vocab_size=4))
    assert math.isnan(_ngram_nats([np.array([0])], [], order=1, vocab_size=4))


def test_baseline_report_shape_and_ordering(corpus):
    tokenizer = Tokenizer.load(corpus / "tokenizer.json")
    report = baseline_report(corpus, tokenizer, split="val", max_train_blocks=200)
    assert "TEXT" in report
    for entry in report.values():
        if not isinstance(entry, dict):
            continue
        assert entry["n_tokens"] > 0
        assert entry["best_ngram"] <= entry["order0"] + 1e-9
        if "uniform" in entry:
            # Real sequences are not uniform over their alphabet.
            assert entry["order0"] <= entry["uniform"] + 1e-9

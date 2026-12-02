"""Regression tests for homology-aware splitting.

The k-mer length used for the similarity sketch has to scale with the alphabet.
With a protein-sized k (5) the 4-letter nucleic alphabet has only 1024 distinct
5-mers, so every pair of nucleic sequences shares some, the transitive merge
chains them all together, and an entire modality collapses into one cluster --
which then lands wholly in one split and empties the held-out set of that
modality.  These tests pin down that behaviour.
"""

import numpy as np
import pytest

from mnemogenomics.data import _K_BY_MODALITY, cluster_records, split_clusters
from mnemogenomics.tokenizer import Modality


def _random_sequences(alphabet: str, n: int, length: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list(alphabet), size=length)) for _ in range(n)]


def test_nucleic_alphabet_needs_a_long_kmer():
    """The exact failure that emptied the held-out split of all nucleic records."""
    sequences = _random_sequences("ACGU", 300, 400, seed=0)
    collapsed = cluster_records(sequences, k=5)
    assert np.bincount(collapsed).max() > 250, "short k should over-merge (the bug)"
    separated = cluster_records(sequences, k=_K_BY_MODALITY[Modality.RNA])
    assert np.bincount(separated).max() == 1, "long k must keep unrelated RNA apart"


def test_protein_kmer_default_keeps_unrelated_proteins_apart():
    sequences = _random_sequences("ACDEFGHIKLMNPQRSTVWY", 300, 200, seed=1)
    ids = cluster_records(sequences, k=_K_BY_MODALITY[Modality.PROTEIN])
    assert np.bincount(ids).max() == 1


def test_near_duplicates_still_merge_at_the_long_kmer():
    base = _random_sequences("ACGT", 1, 600, seed=2)[0]
    variants = [base]
    rng = np.random.default_rng(3)
    for _ in range(5):  # a handful of point substitutions each
        seq = list(base)
        for position in rng.integers(0, len(base), size=6):
            seq[int(position)] = "ACGT"[int(rng.integers(0, 4))]
        variants.append("".join(seq))
    variants += _random_sequences("ACGT", 5, 600, seed=4)
    ids = cluster_records(variants, k=_K_BY_MODALITY[Modality.DNA])
    assert len(set(ids[:6].tolist())) == 1, "point mutants must stay together"
    assert len(set(ids[6:].tolist())) == 5, "unrelated sequences must stay apart"


def test_clustering_per_modality_cannot_chain_across_modalities():
    protein = _random_sequences("ACDEFGHIKLMNPQRSTVWY", 40, 150, seed=5)
    rna = _random_sequences("ACGU", 40, 300, seed=6)
    modalities = [Modality.PROTEIN] * 40 + [Modality.RNA] * 40
    ids = cluster_records(protein + rna, modalities=modalities)
    assert not set(ids[:40].tolist()) & set(ids[40:].tolist())


def test_stratified_split_gives_every_stratum_held_out_records():
    """Pooling the strata lets one of them monopolise the held-out budget."""
    cluster_ids = np.arange(600)
    strata = ["PROTEIN"] * 500 + ["RNA"] * 100
    assignment = split_clusters(
        cluster_ids, val_fraction=0.1, test_fraction=0.1, seed=0, strata=strata
    )
    for name, start, stop in (("PROTEIN", 0, 500), ("RNA", 500, 600)):
        local = assignment[start:stop]
        for split in (1, 2):
            count = int((local == split).sum())
            expected = 0.1 * (stop - start)
            assert count == pytest.approx(expected, abs=2), f"{name} split {split}: {count}"


def test_oversized_cluster_is_left_in_training():
    # One cluster holds 80 of 100 records; a 10% validation split cannot take it.
    cluster_ids = np.array([0] * 80 + list(range(1, 21)))
    assignment = split_clusters(cluster_ids, val_fraction=0.1, test_fraction=0.1, seed=0)
    assert set(assignment[:80].tolist()) == {0}
    assert int((assignment == 1).sum()) <= 2 * 10


def test_split_is_deterministic_under_a_seed():
    cluster_ids = np.repeat(np.arange(100), 3)
    a = split_clusters(cluster_ids, val_fraction=0.1, test_fraction=0.1, seed=11)
    b = split_clusters(cluster_ids, val_fraction=0.1, test_fraction=0.1, seed=11)
    c = split_clusters(cluster_ids, val_fraction=0.1, test_fraction=0.1, seed=12)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_no_cluster_spans_two_splits():
    rng = np.random.default_rng(7)
    cluster_ids = rng.integers(0, 120, size=900)
    strata = ["s" + str(i % 3) for i in range(900)]
    assignment = split_clusters(
        cluster_ids, val_fraction=0.15, test_fraction=0.15, seed=0, strata=strata
    )
    for cluster in np.unique(cluster_ids):
        sel = assignment[cluster_ids == cluster]
        assert len(set(sel.tolist())) == 1


def test_empty_input():
    assert cluster_records([]).shape == (0,)
    assert split_clusters(np.zeros(0, dtype=np.int64), val_fraction=0.1, test_fraction=0.1, seed=0).shape == (0,)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        cluster_records(["AC", "GT"], modalities=[Modality.DNA])
    with pytest.raises(ValueError, match="same length"):
        split_clusters(
            np.arange(3), val_fraction=0.1, test_fraction=0.1, seed=0, strata=["a"]
        )

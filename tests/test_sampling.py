"""Tests for the stratified reservoir and the RNA transcription rule."""

import json

import numpy as np
import pytest

from mnemogenomics.data import (
    BuildConfig,
    _StratifiedReservoir,
    build_dataset,
    is_rna_biotype,
    transcribe,
)
from tests.test_data import DNA, PROTEIN, RNA, _write_fasta


def test_reservoir_respects_capacity():
    reservoir = _StratifiedReservoir({"A": 10}, default=0, seed=0)
    for i in range(1000):
        reservoir.add("A", i)
    assert len(reservoir.items["A"]) == 10
    assert reservoir.seen["A"] == 1000


def test_reservoir_default_capacity_and_unlimited():
    reservoir = _StratifiedReservoir({"A": 0}, default=3, seed=0)
    for i in range(100):
        reservoir.add("A", i)  # explicit 0 means unlimited
        reservoir.add("B", i)  # falls back to the default of 3
    assert len(reservoir.items["A"]) == 100
    assert len(reservoir.items["B"]) == 3


def test_modality_level_quota_applies_to_its_strata():
    reservoir = _StratifiedReservoir({"RNA": 5}, default=0, seed=0)
    for i in range(50):
        reservoir.add("RNA:lncrna", i)
    assert len(reservoir.items["RNA:lncrna"]) == 5


def test_reservoir_sample_is_uniform_not_prefix():
    """Algorithm R must draw from the whole stream, not just its start."""
    capacity, stream = 50, 5000
    means = []
    for seed in range(12):
        reservoir = _StratifiedReservoir({"A": capacity}, default=0, seed=seed)
        for i in range(stream):
            reservoir.add("A", i)
        means.append(np.mean(reservoir.items["A"]))
    # A prefix sample would have a mean near 25; a uniform one near 2500.
    assert 0.35 * stream < float(np.mean(means)) < 0.65 * stream


def test_reservoir_add_reports_membership():
    reservoir = _StratifiedReservoir({"A": 1}, default=0, seed=0)
    assert reservoir.add("A", "first") is True
    results = [reservoir.add("A", i) for i in range(200)]
    # Some offers are accepted (replacing the incumbent) and some are not.
    assert any(results) and not all(results)
    assert len(reservoir.items["A"]) == 1


@pytest.mark.parametrize(
    "biotype", ["lncRNA", "snRNA", "misc_RNA", "tRNA", "Mt_tRNA", "mirna", "mRNA"]
)
def test_rna_biotypes_recognised(biotype):
    assert is_rna_biotype(biotype)


@pytest.mark.parametrize("biotype", ["protein_coding", "protein", "cds", "", "pseudogene"])
def test_non_rna_biotypes_rejected(biotype):
    assert not is_rna_biotype(biotype)


def test_transcribe_replaces_thymine_only():
    assert transcribe("ACGTNRYT") == "ACGUNRYU"


def test_ncrna_records_are_transcribed_and_labelled_rna(tmp_path):
    """An Ensembl ncRNA entry arrives as DNA and must end up as RNA."""
    entries = [
        (
            f"ENST{i:011d}.1 ncrna chromosome:GRCh38:5:1:99:1 gene:ENSG{i:011d}.1 "
            f"gene_biotype:snRNA transcript_biotype:snRNA gene_symbol:RNU{i} "
            f"description:small nuclear rna {i}",
            DNA[:40] + "ATG" * (i + 1),
        )
        for i in range(12)
    ] + [
        (
            f"sp|P{i:05d}|T{i}_HUMAN Test protein {i} OS=Homo sapiens OX=9606 "
            f"GN=T{i} PE=1 SV=1",
            PROTEIN[:40] + "WEP" * (i + 1),
        )
        for i in range(12)
    ]
    path = _write_fasta(tmp_path / "mixed.fa", entries)
    manifest = build_dataset(
        [path],
        tmp_path / "out",
        BuildConfig(block_size=256, max_sequence_chars=120, val_fraction=0.1, test_fraction=0.1),
    )
    assert manifest["records"]["by_modality"] == {"RNA": 12, "PROTEIN": 12}
    assert manifest["scan"]["transcribed"] == 12

    records = [
        json.loads(line)
        for line in (tmp_path / "out" / "records.jsonl").read_text().splitlines()
    ]
    for record in records:
        if record["modality"] == "RNA":
            assert "T" not in record["sequence"]
            assert "U" in record["sequence"]


def test_transcription_can_be_disabled(tmp_path):
    entries = [
        (
            f"ENST{i:011d}.1 ncrna chromosome:GRCh38:5:1:99:1 gene:ENSG{i:011d}.1 "
            f"gene_biotype:snRNA transcript_biotype:snRNA description:small nuclear rna {i}",
            DNA[:40] + "ATG" * (i + 1),
        )
        for i in range(8)
    ]
    path = _write_fasta(tmp_path / "n.fa", entries)
    manifest = build_dataset(
        [path],
        tmp_path / "out",
        BuildConfig(block_size=256, transcribe_rna=False, val_fraction=0.0, test_fraction=0.0),
    )
    assert manifest["records"]["by_modality"] == {"DNA": 8}
    assert "transcribed" not in manifest["scan"]


def test_biotype_stratification_balances_the_corpus(tmp_path):
    """Without per-biotype quotas a dominant biotype swamps everything else."""
    entries = []
    for i in range(400):
        entries.append(
            (
                f"ENST{i:011d}.1 ncrna chromosome:GRCh38:1:1:99:1 gene:ENSG{i:011d}.1 "
                f"gene_biotype:lncRNA transcript_biotype:lncRNA description:long noncoding {i}",
                DNA[:30] + "ATG" * (i + 1),
            )
        )
    for i in range(30):
        entries.append(
            (
                f"ENSTS{i:010d}.1 ncrna chromosome:GRCh38:2:1:99:1 gene:ENSGS{i:010d}.1 "
                f"gene_biotype:snRNA transcript_biotype:snRNA description:small nuclear {i}",
                RNA[:30] + "UUU" * (i + 1),
            )
        )
    path = _write_fasta(tmp_path / "n.fa", entries)
    manifest = build_dataset(
        [path],
        tmp_path / "out",
        BuildConfig(
            block_size=256,
            default_quota=30,
            val_fraction=0.0,
            test_fraction=0.0,
            max_sequence_chars=150,
        ),
    )
    biotypes = manifest["records"]["by_biotype"]
    assert biotypes["lncrna"] == 30
    assert biotypes["snrna"] == 30
    assert manifest["records"]["strata"]["RNA:lncrna"]["seen"] == 400

import gzip
import json

import numpy as np
import pytest

from mnemogenomics.data import (
    BuildConfig,
    PackedDataset,
    build_dataset,
    cluster_records,
    detect_modality,
    iter_fasta,
    split_clusters,
)
from mnemogenomics.tokenizer import Modality, Tokenizer

PROTEIN = "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNAL"
DNA = "ATGTTGAATAGTTCAAGAAAATATGCTTGTCGTTCCCTATTCAGACAAGCGAACGTCTCAATGGCAATTGCAGGTCTAA"
RNA = "ACGAAUCUCUUUGCCUUUUGGCUUAGAUCAAGUGUAGUAUCUGUUCUUUUCAGUGUAACAACUGAAAUGACCUCAAUGAG"


def _write_fasta(path, entries, *, gz=False):
    text = "".join(f">{h}\n{_wrap(s)}\n" for h, s in entries)
    if gz:
        with gzip.open(path, "wt") as handle:
            handle.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def _wrap(seq, width=60):
    return "\n".join(seq[i : i + width] for i in range(0, len(seq), width))


# ------------------------------------------------------------------ iter_fasta


def test_iter_fasta_joins_wrapped_lines(tmp_path):
    path = _write_fasta(tmp_path / "a.fa", [("h1 desc", PROTEIN), ("h2 desc", DNA)])
    records = list(iter_fasta(path))
    assert [r[0] for r in records] == ["h1 desc", "h2 desc"]
    assert records[0][1] == PROTEIN
    assert records[1][1] == DNA


def test_iter_fasta_handles_gzip_and_limit(tmp_path):
    path = _write_fasta(tmp_path / "a.fa.gz", [("h1", PROTEIN)] * 5, gz=True)
    assert len(list(iter_fasta(path))) == 5
    assert len(list(iter_fasta(path, limit=2))) == 2


def test_iter_fasta_ignores_leading_junk(tmp_path):
    path = tmp_path / "a.fa"
    path.write_text(f"stray line\n>h1 d\n{PROTEIN}\n", encoding="utf-8")
    assert list(iter_fasta(path)) == [("h1 d", PROTEIN)]


# ------------------------------------------------------------ modality detection


@pytest.mark.parametrize(
    ("sequence", "expected"),
    [
        (PROTEIN, Modality.PROTEIN),
        (DNA, Modality.DNA),
        (RNA, Modality.RNA),
        ("ACGT" * 50, Modality.DNA),
        ("ACGU" * 50, Modality.RNA),
        ("", None),
    ],
)
def test_detect_modality(sequence, expected):
    assert detect_modality(sequence) is expected


def test_ambiguous_short_sequence_uses_hint():
    # 'GCCGCC' is spellable as DNA and as Ala-Ala in protein; no T and no U.
    assert detect_modality("GCCGCCGCC") is None
    assert detect_modality("GCCGCCGCC", hint="protein") is Modality.PROTEIN
    assert detect_modality("GCCGCCGCC", hint="snRNA") is Modality.RNA


def test_protein_detected_from_a_few_distinctive_residues():
    # Mostly ACGT-spellable; the glutamates and prolines give it away.  Note that
    # W, R, Y, K, M, S, B, D, H and V are *not* evidence of protein: they are all
    # IUPAC nucleotide ambiguity codes too.
    assert detect_modality("AAACCCGGGTTTAAACCCGGGTTTEAAACCCGGGTTTP") is Modality.PROTEIN
    assert detect_modality("AAACCCGGGTTTAAACCCGGGTTTWAAACCCGGGTTTW") is Modality.DNA


# -------------------------------------------------------------------- clustering


def test_cluster_records_groups_near_duplicates():
    base = PROTEIN
    mutated = base[:40] + "K" + base[41:]  # one substitution
    unrelated = "WWWWYYYYFFFFHHHHPPPPCCCCMMMMNNNNQQQQ"
    ids = cluster_records([base, mutated, unrelated])
    assert ids[0] == ids[1]
    assert ids[2] != ids[0]


def test_cluster_records_handles_short_sequences():
    ids = cluster_records(["AC", "AC", "GT"])
    assert ids.shape == (3,)
    assert ids[0] == ids[1]


def test_split_clusters_keeps_clusters_intact():
    cluster_ids = np.repeat(np.arange(50), 4)
    assignment = split_clusters(cluster_ids, val_fraction=0.2, test_fraction=0.2, seed=0)
    for cluster in range(50):
        sel = assignment[cluster_ids == cluster]
        assert len(set(sel.tolist())) == 1, "a cluster was split across two splits"
    assert set(assignment.tolist()) == {0, 1, 2}


# ----------------------------------------------------------------- build_dataset


def _pseudo_sequence(alphabet: str, length: int, seed: int) -> str:
    """A deterministic, low-similarity sequence.

    The build pipeline deliberately keeps near-duplicates together when it splits,
    so a fixture of mutually similar sequences would legitimately yield an empty
    validation split.  Drawing residues pseudo-randomly gives singleton clusters.
    """
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list(alphabet), size=length))


@pytest.fixture
def corpus(tmp_path):
    entries = []
    for i in range(60):
        entries.append(
            (
                f"sp|P{i:05d}|TEST{i}_HUMAN Test protein {i} OS=Homo sapiens OX=9606 "
                f"GN=TST{i} PE=1 SV=1",
                _pseudo_sequence("ACDEFGHIKLMNPQRSTVWY", 60 + (i % 40), 1000 + i),
            )
        )
    for i in range(30):
        entries.append(
            (
                f"YBR{i:03d}W_mRNA cds chromosome:R64-1-1:II:1:2:1 gene:YBR{i:03d}W "
                f"gene_biotype:protein_coding transcript_biotype:protein_coding "
                f"gene_symbol:GEN{i} description:Test gene product {i}",
                _pseudo_sequence("ACGT", 60 + (i % 30), 2000 + i),
            )
        )
    for i in range(20):
        entries.append(
            (
                f"Homo_sapiens_tRNA-Ala-AGC-{i}-1 (tRNAscan-SE ID: chr1.trna{i}) "
                f"chr1:1-70 (+) Ala (AGC) 70 bp Sc: 70.0",
                _pseudo_sequence("ACGU", 60 + (i % 30), 3000 + i),
            )
        )
    path = _write_fasta(tmp_path / "mixed.fa", entries)
    out = tmp_path / "corpus"
    manifest = build_dataset(
        [path],
        out,
        BuildConfig(
            block_size=256,
            max_sequence_chars=120,
            min_sequence_chars=16,
            val_fraction=0.15,
            test_fraction=0.1,
            seed=7,
        ),
    )
    return out, manifest


def test_build_dataset_writes_every_artefact(corpus):
    out, manifest = corpus
    for name in ("manifest.json", "tokenizer.json", "records.jsonl"):
        assert (out / name).exists()
    for split in ("train", "val", "test"):
        for kind in ("tokens", "mask", "docid"):
            assert (out / f"{split}.{kind}.bin").exists()
    assert manifest["records"]["total_kept"] == 110
    assert set(manifest["records"]["by_modality"]) == {"PROTEIN", "DNA", "RNA"}


def test_packed_blocks_are_well_formed(corpus):
    out, manifest = corpus
    tok = Tokenizer.load(out / "tokenizer.json")
    dataset = PackedDataset.open(out, "train")
    assert len(dataset) > 0
    assert dataset.tokens.shape[1] == manifest["block_size"]

    tokens = np.asarray(dataset.tokens)
    masks = np.asarray(dataset.loss_mask)
    docs = np.asarray(dataset.doc_ids)

    # Padding positions carry doc id 0 and are never targets.
    pad = docs == 0
    assert np.all(tokens[pad] == tok.pad_id)
    assert not masks[pad].any()

    # Every document is a complete example: begins with BOS, ends with EOS.
    for row in range(tokens.shape[0]):
        for doc in np.unique(docs[row]):
            if doc == 0:
                continue
            span = tokens[row][docs[row] == doc]
            assert span[0] == tok.bos_id
            assert span[-1] == tok.eos_id
            assert int((span == tok.sep_id).sum()) == 1
            # The target span is a contiguous suffix.
            span_mask = masks[row][docs[row] == doc]
            flip = np.flatnonzero(span_mask)
            assert flip.size > 0
            assert np.array_equal(flip, np.arange(flip[0], span_mask.size))


def test_splits_are_cluster_disjoint(corpus):
    out, _ = corpus
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    by_split = {}
    for record in records:
        by_split.setdefault(record["split"], set()).add(record["cluster"])
    assert by_split
    if "val" in by_split and "test" in by_split:
        assert not (by_split["val"] & by_split["test"])


def test_held_out_records_carry_full_sequences(corpus):
    out, _ = corpus
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert records
    assert all(r["sequence"] and r["description"] for r in records)
    assert all(r["split"] in {"val", "test"} for r in records)


def test_both_directions_produce_two_examples_per_record(corpus):
    _, manifest = corpus
    total = sum(v["examples"] for v in manifest["packing"].values())
    assert total == 2 * manifest["records"]["total_kept"]


def test_empty_input_raises(tmp_path):
    path = _write_fasta(tmp_path / "e.fa", [("h", "AC")])
    with pytest.raises(RuntimeError, match="no usable records"):
        build_dataset([path], tmp_path / "out", BuildConfig(min_sequence_chars=16))

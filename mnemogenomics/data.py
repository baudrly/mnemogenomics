"""Corpus construction: streaming FASTA parsing, modality detection, homology-aware
splitting and example packing.

Three things here are deliberately different from the nanoGPT-style pipeline the
project started from, and each fixes a defect that made the original numbers
meaningless:

**Record-level, homology-aware splits.**  The original concatenated every example
into one token stream and then sliced ``train``/``val`` by *token offset*.  Both
directions of the same record (description->sequence and sequence->description)
could therefore land on opposite sides of the split, so the validation loss was
partly measured on sequences the model had already been shown.  Here the split is
applied to *clusters* of near-duplicate records, found with a MinHash/LSH pass
over k-mer sketches, so neither exact duplicates nor close homologues can straddle
the boundary.

**Document-aware packing.**  Random offsets into a concatenated stream cut
examples in half, which trains the model on fragments whose prompt it never saw.
Examples are instead greedily packed into blocks, and the document index of every
position is stored alongside the tokens so that attention can be made
block-diagonal (see :class:`~mnemogenomics.model.GPT`).

**Loss masks.**  Prompt positions are stored masked-out, so the training loss is a
conditional log-likelihood rather than a blend of the conditional and the prompt's
own marginal.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from mnemogenomics.headers import ParsedHeader, parse_header
from mnemogenomics.tokenizer import (
    DNA_ALPHABET,
    PROTEIN_ALPHABET,
    RNA_ALPHABET,
    Modality,
    Task,
    Tokenizer,
)

__all__ = [
    "Record",
    "iter_fasta",
    "detect_modality",
    "build_dataset",
    "BuildConfig",
    "PackedDataset",
    "cluster_records",
]

log = logging.getLogger("mnemogenomics.data")

# --------------------------------------------------------------------- records


@dataclass(slots=True)
class Record:
    """One FASTA entry with its parsed header and inferred modality."""

    header: ParsedHeader
    sequence: str
    modality: Modality
    description: str = ""

    def __post_init__(self) -> None:
        if not self.description:
            self.description = self.header.render()

    @property
    def length(self) -> int:
        return len(self.sequence)

    def digest(self) -> str:
        return hashlib.blake2b(self.sequence.encode("ascii"), digest_size=16).hexdigest()


def _open_maybe_gzip(path: str | Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def iter_fasta(
    path: str | Path, *, limit: int | None = None, upper: bool = True
) -> Iterator[tuple[str, str]]:
    """Stream ``(header, sequence)`` pairs.  Constant memory, handles ``.gz``.

    The sequence lines of one record are accumulated in a list and joined once,
    which is O(n) rather than the O(n^2) of repeated string concatenation.
    """
    count = 0
    with _open_maybe_gzip(path) as handle:
        header: str | None = None
        chunks: list[str] = []
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    seq = "".join(chunks)
                    yield header, seq.upper() if upper else seq
                    count += 1
                    if limit is not None and count >= limit:
                        return
                header = line[1:].rstrip("\n\r")
                chunks = []
            elif header is not None:
                chunks.append(line.strip())
        if header is not None:
            seq = "".join(chunks)
            yield header, seq.upper() if upper else seq


# ----------------------------------------------------------- modality detection

_DNA_SET = frozenset(DNA_ALPHABET)
_RNA_SET = frozenset(RNA_ALPHABET)
_PROTEIN_SET = frozenset(PROTEIN_ALPHABET)
#: Residues that cannot appear in a nucleic-acid sequence under any IUPAC code.
_PROTEIN_ONLY = frozenset(PROTEIN_ALPHABET) - _DNA_SET - _RNA_SET

#: Biotypes whose mature product is RNA.  Public ncRNA FASTA files are
#: distributed in the DNA alphabet (thymine, not uracil) because they record the
#: genomic locus rather than the transcript, so composition alone would label
#: every ncRNA record as DNA and the RNA modality would stay empty.  Records whose
#: biotype appears here are transcribed (T -> U) and labelled RNA, which is what
#: the molecule actually is.  Protein-coding CDS records are deliberately absent:
#: a CDS is cited as DNA.
_RNA_BIOTYPES: frozenset[str] = frozenset(
    {
        "lncrna",
        "mirna",
        "misc rna",
        "ncrna",
        "rrna",
        "scarna",
        "scrna",
        "snrna",
        "snorna",
        "srna",
        "trna",
        "mt trna",
        "mt rrna",
        "vault rna",
        "ribozyme",
        "antisense",
        "retained intron",
        "processed transcript",
        "mrna",
        "pre mirna",
        "pirna",
        "y rna",
        "telomerase rna",
        "guide rna",
    }
)


def is_rna_biotype(biotype: str) -> bool:
    return biotype.strip().lower().replace("_", " ") in _RNA_BIOTYPES


def transcribe(sequence: str) -> str:
    """DNA -> RNA: replace thymine with uracil (and the IUPAC-neutral rest stays)."""
    return sequence.replace("T", "U").replace("t", "u")


_BIOTYPE_HINTS: dict[str, Modality] = {
    "protein": Modality.PROTEIN,
    "protein coding": Modality.DNA,
    "peptide": Modality.PROTEIN,
    "mrna": Modality.RNA,
    "ncrna": Modality.RNA,
    "lncrna": Modality.RNA,
    "mirna": Modality.RNA,
    "snrna": Modality.RNA,
    "snorna": Modality.RNA,
    "rrna": Modality.RNA,
    "trna": Modality.RNA,
    "misc rna": Modality.RNA,
    "cds": Modality.DNA,
    "gene": Modality.DNA,
}


def detect_modality(sequence: str, *, hint: str = "") -> Modality | None:
    """Infer the modality of ``sequence``.

    Returns ``None`` when the composition is genuinely ambiguous, which the caller
    should treat as "skip this record" rather than guessing: a protein silently
    labelled DNA is worse than a missing example.

    The decision uses composition, not just alphabet membership, because short
    peptides made only of ``ACGT``-spelled residues (Ala/Cys/Gly/Thr) are
    indistinguishable from DNA by alphabet alone.  A ``hint`` taken from the
    header's biotype field breaks exactly those ties.
    """
    if not sequence:
        return None
    counts = Counter(sequence)
    n = len(sequence)

    protein_only = sum(counts[c] for c in _PROTEIN_ONLY if c in counts)
    has_t, has_u = counts.get("T", 0), counts.get("U", 0)

    if protein_only / n > 0.02:
        return Modality.PROTEIN

    nucleic_core = sum(counts[c] for c in "ACGTUN")
    if nucleic_core / n >= 0.9:
        if has_u > has_t:
            return Modality.RNA
        if has_t > 0:
            return Modality.DNA
        # No T and no U: a GC-only or heavily ambiguous stretch.  Defer to the hint.
        hinted = _BIOTYPE_HINTS.get(hint.strip().lower())
        if hinted is not None:
            return hinted
        return Modality.DNA if n > 40 else None

    if sum(counts[c] for c in _PROTEIN_SET if c in counts) / n >= 0.9:
        return Modality.PROTEIN

    hinted = _BIOTYPE_HINTS.get(hint.strip().lower())
    return hinted


# ------------------------------------------------------- homology-aware splits

#: k-mer length used for the similarity sketch, per modality.  The value has to
#: be large enough that the k-mer space dwarfs the sequences being compared,
#: otherwise *every* pair shares k-mers by chance and the transitive merge
#: collapses the whole modality into one cluster.  A 4-letter nucleic alphabet
#: has only 4**k k-mers, so it needs a much longer k than a 20-letter protein
#: alphabet: 4**14 = 2.7e8 against 20**5 = 3.2e6.
_K_BY_MODALITY: dict[Modality, int] = {
    Modality.DNA: 14,
    Modality.RNA: 14,
    Modality.PROTEIN: 5,
    Modality.TEXT: 5,
}
_KMER_K = 5


def _sketch(sequence: str, *, num_hashes: int, k: int = _KMER_K) -> np.ndarray:
    """MinHash sketch of the k-mer set of ``sequence``.

    Implemented as a vectorised rolling hash: the sequence is converted to a byte
    array once and the k-mer hashes are produced by ``num_hashes`` affine
    permutations of a single 64-bit base hash, which is the standard cheap
    approximation to independent hash functions and is ample for the
    near-duplicate detection this is used for.
    """
    raw = np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8).astype(np.uint64)
    if raw.size < k:
        raw = np.pad(raw, (0, k - raw.size), constant_values=np.uint64(ord("X")))
    windows = np.lib.stride_tricks.sliding_window_view(raw, k)
    # Polynomial hash over the window, mod 2**64 (numpy wraps naturally).
    base = np.uint64(1099511628211)
    acc = np.zeros(windows.shape[0], dtype=np.uint64)
    for i in range(k):
        acc = acc * base + windows[:, i] + np.uint64(1)
    # Mix, to spread the low-entropy polynomial output across the word.
    acc ^= acc >> np.uint64(33)
    acc *= np.uint64(0xFF51AFD7ED558CCD)
    acc ^= acc >> np.uint64(33)

    a = (np.arange(num_hashes, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)) | np.uint64(1)
    b = np.arange(num_hashes, dtype=np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
    # (num_hashes, n_windows) permutations; min over windows.
    perm = (a[:, None] * acc[None, :]) + b[:, None]
    return perm.min(axis=1)


class _DisjointSet:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return int(root)

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def cluster_records(
    sequences: Sequence[str],
    *,
    modalities: Sequence[Modality] | None = None,
    k: int | None = None,
    bands: int = 8,
    rows: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Group near-duplicate sequences, returning a cluster id per sequence.

    MinHash + LSH banding: two sequences are linked when any of ``bands``
    consecutive groups of ``rows`` sketch values agree, which approximates a
    Jaccard-similarity threshold of ``(1/bands) ** (1/rows)`` on their k-mer sets
    (0.35 at the defaults).  Linked pairs are merged transitively, so a whole
    protein family collapses to one cluster and cannot be split across the
    train/validation boundary.

    When ``modalities`` is given, each modality is clustered on its own, with the
    k-mer length from :data:`_K_BY_MODALITY`, and the resulting ids are kept
    disjoint.  Mixing modalities in one pass is not merely wasteful -- a protein
    and an mRNA have no reason to share k-mers -- it is unsound, because the
    transitive merge can chain unrelated records together through a single
    accidental collision.
    """
    n = len(sequences)
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    if modalities is not None:
        if len(modalities) != n:
            raise ValueError("modalities must be the same length as sequences")
        out = np.zeros(n, dtype=np.int64)
        offset = 0
        groups: dict[Modality, list[int]] = defaultdict(list)
        for i, modality in enumerate(modalities):
            groups[modality].append(i)
        for modality, indices in groups.items():
            sub = cluster_records(
                [sequences[i] for i in indices],
                k=_K_BY_MODALITY.get(modality, _KMER_K),
                bands=bands,
                rows=rows,
                seed=seed,
            )
            out[np.asarray(indices)] = sub + offset
            offset += int(sub.max()) + 1 if sub.size else 0
        return out

    k = k or _KMER_K
    num_hashes = bands * rows
    sketches = np.empty((n, num_hashes), dtype=np.uint64)
    for i, seq in enumerate(sequences):
        sketches[i] = _sketch(seq, num_hashes=num_hashes, k=k)

    dsu = _DisjointSet(n)
    for band in range(bands):
        block = sketches[:, band * rows : (band + 1) * rows]
        # Hash each band's rows to one key, then group identical keys.
        keys = np.zeros(n, dtype=np.uint64)
        for r in range(rows):
            keys = keys * np.uint64(0x100000001B3) + block[:, r]
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        # Boundaries of runs of equal keys.
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends):
            if e - s < 2:
                continue
            group = order[s:e]
            first = int(group[0])
            for other in group[1:]:
                dsu.union(first, int(other))

    roots = np.fromiter((dsu.find(i) for i in range(n)), dtype=np.int64, count=n)
    _, cluster_ids = np.unique(roots, return_inverse=True)
    return cluster_ids.astype(np.int64)


def split_clusters(
    cluster_ids: np.ndarray,
    *,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    strata: Sequence[str] | None = None,
    overshoot_tolerance: float = 1.5,
) -> np.ndarray:
    """Assign each record to 0=train, 1=val, 2=test, keeping clusters intact.

    Clusters are visited in random order and taken greedily until each held-out
    split reaches its target record count.  Two details matter:

    *Stratification.*  When ``strata`` is given the procedure runs independently
    within each stratum, so the held-out splits inherit the corpus composition.
    Pooling the strata instead lets one modality monopolise the held-out data --
    a single large cluster can absorb the entire validation budget and leave the
    split with nothing from the other modalities, which makes every per-modality
    number unmeasurable.

    *Overshoot control.*  Cluster sizes are heavily skewed, so a cluster that
    would overshoot the remaining budget by more than ``overshoot_tolerance`` is
    passed over and stays in training.  Without this a single large family turns a
    3% validation split into a 30% one.
    """
    n = cluster_ids.size
    if n == 0:
        return np.zeros(0, dtype=np.int8)
    if strata is None:
        strata = ["all"] * n
    if len(strata) != n:
        raise ValueError("strata must be the same length as cluster_ids")

    # The cluster is the atomic unit: a cluster must never span two splits, or
    # the homology guarantee is void.  Each cluster is therefore assigned a single
    # stratum -- the one most of its records belong to -- and the greedy fill then
    # runs over clusters, not records.  Doing it the other way round (grouping
    # records by stratum first) lets a cluster whose members span two strata be
    # torn apart, which is how near-duplicates leak across the boundary.
    clusters, inverse = np.unique(cluster_ids, return_inverse=True)
    stratum_names = sorted(set(strata))
    stratum_index = {name: i for i, name in enumerate(stratum_names)}
    codes = np.fromiter((stratum_index[s] for s in strata), dtype=np.int64, count=n)
    votes = np.zeros((clusters.size, len(stratum_names)), dtype=np.int64)
    np.add.at(votes, (inverse, codes), 1)
    cluster_stratum = votes.argmax(axis=1)
    cluster_sizes = np.bincount(inverse, minlength=clusters.size)

    rng = np.random.default_rng(seed)
    cluster_assignment = np.zeros(clusters.size, dtype=np.int8)
    for code, name in enumerate(stratum_names):
        members = np.flatnonzero(cluster_stratum == code)
        if members.size == 0:
            continue
        total = int(cluster_sizes[members].sum())
        targets = [int(round(total * val_fraction)), int(round(total * test_fraction))]
        filled = [0, 0]
        for cluster in members[rng.permutation(members.size)]:
            size = int(cluster_sizes[cluster])
            for split in (1, 2):
                remaining = targets[split - 1] - filled[split - 1]
                if remaining <= 0:
                    continue
                if size > max(1, remaining * overshoot_tolerance):
                    continue  # too big for what is left: leave it in training
                cluster_assignment[cluster] = split
                filled[split - 1] += size
                break
        for split, split_name in ((1, "val"), (2, "test")):
            if targets[split - 1] > 0 and filled[split - 1] == 0:
                log.warning(
                    "stratum %r contributes nothing to the %s split: its %d records "
                    "form clusters too large to hold out (largest %d). Either the "
                    "stratum is dominated by near-duplicates or it is too small.",
                    name,
                    split_name,
                    total,
                    int(cluster_sizes[members].max()),
                )
    return cluster_assignment[inverse]


# ------------------------------------------------------------------- packing


@dataclass(slots=True)
class BuildConfig:
    """Options for :func:`build_dataset`."""

    block_size: int = 512
    max_sequence_chars: int = 384
    min_sequence_chars: int = 16
    max_description_chars: int = 180
    min_description_chars: int = 8
    val_fraction: float = 0.02
    test_fraction: float = 0.02
    both_directions: bool = True
    limit: int | None = None
    seed: int = 1337
    dedup: bool = True
    cluster_split: bool = True
    require_structured_header: bool = False
    #: Transcribe records whose biotype says their mature product is RNA.
    transcribe_rna: bool = True
    #: How records are grouped for quota purposes: by modality, or by modality and
    #: biotype together.  The latter is what keeps a corpus from being 96% lncRNA
    #: simply because that is what dominates a public ncRNA download.
    stratify: Literal["modality", "modality+biotype"] = "modality+biotype"
    #: Explicit caps, keyed by stratum (``"RNA:lncrna"``) or by modality
    #: (``"PROTEIN"``, which caps every stratum of that modality combined).
    quota: dict[str, int] = field(default_factory=dict)
    #: Cap applied to any stratum with no explicit entry (0 = unlimited).
    default_quota: int = 0
    #: Reservoir cap on records held in memory while scanning (0 = unlimited).
    max_records: int = 0

    def to_json(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class PackedDataset:
    """Memory-mapped view of one split of a packed corpus."""

    tokens: np.ndarray  # (n_blocks, block_size) uint8
    loss_mask: np.ndarray  # (n_blocks, block_size) uint8 (0/1)
    doc_ids: np.ndarray  # (n_blocks, block_size) uint8
    block_size: int

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    @classmethod
    def open(cls, directory: str | Path, split: str) -> PackedDataset:
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        block_size = int(manifest["block_size"])
        counts = manifest["blocks"]
        if split not in counts:
            raise KeyError(f"split {split!r} not in corpus (have {sorted(counts)})")
        n = int(counts[split])
        shape = (n, block_size)

        def _map(name: str) -> np.ndarray:
            path = directory / f"{split}.{name}.bin"
            if n == 0:
                return np.zeros(shape, dtype=np.uint8)
            return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)

        return cls(
            tokens=_map("tokens"),
            loss_mask=_map("mask"),
            doc_ids=_map("docid"),
            block_size=block_size,
        )


class _BlockPacker:
    """Greedy first-fit packer writing fixed-size blocks to disk.

    Examples are never split across blocks.  A block is flushed when the next
    example would not fit; the remainder is padded and masked out.  ``doc_ids``
    numbers the examples within a block from 1, with 0 reserved for padding, so
    attention can be made block-diagonal without a separate bookkeeping array.
    """

    def __init__(self, directory: Path, split: str, block_size: int, pad_id: int) -> None:
        self.block_size = block_size
        self.pad_id = pad_id
        # Long-lived handles: a packer streams many gigabytes across many calls,
        # so the files stay open for the object's lifetime and are released by
        # close() or by leaving the with-block.
        self._stack = ExitStack()
        self._tok = self._stack.enter_context(
            open(directory / f"{split}.tokens.bin", "wb")  # noqa: SIM115
        )
        self._msk = self._stack.enter_context(
            open(directory / f"{split}.mask.bin", "wb")  # noqa: SIM115
        )
        self._doc = self._stack.enter_context(
            open(directory / f"{split}.docid.bin", "wb")  # noqa: SIM115
        )
        self._reset()
        self.n_blocks = 0
        self.n_examples = 0
        self.n_pad = 0
        self.n_target_tokens = 0

    def _reset(self) -> None:
        self._buf_tok = np.full(self.block_size, self.pad_id, dtype=np.uint8)
        self._buf_msk = np.zeros(self.block_size, dtype=np.uint8)
        self._buf_doc = np.zeros(self.block_size, dtype=np.uint8)
        self._cursor = 0
        self._doc_counter = 0

    def add(self, tokens: np.ndarray, mask: np.ndarray) -> None:
        size = tokens.size
        if size > self.block_size:
            raise ValueError(f"example of {size} tokens exceeds block_size={self.block_size}")
        # 255 is the largest doc id an uint8 can hold; flush rather than overflow.
        if self._cursor + size > self.block_size or self._doc_counter >= 255:
            self.flush()
        end = self._cursor + size
        self._buf_tok[self._cursor : end] = tokens
        self._buf_msk[self._cursor : end] = mask
        self._doc_counter += 1
        self._buf_doc[self._cursor : end] = self._doc_counter
        self._cursor = end
        self.n_examples += 1
        self.n_target_tokens += int(mask.sum())

    def flush(self) -> None:
        if self._cursor == 0:
            return
        self.n_pad += self.block_size - self._cursor
        self._tok.write(self._buf_tok.tobytes())
        self._msk.write(self._buf_msk.tobytes())
        self._doc.write(self._buf_doc.tobytes())
        self.n_blocks += 1
        self._reset()

    def __enter__(self) -> _BlockPacker:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self.flush()
        self._stack.close()


# ------------------------------------------------------------------- building


class _StratifiedReservoir:
    """Uniform sample of a bounded size from each stratum of an unbounded stream.

    Algorithm R per stratum: the i-th item of a stratum replaces a uniformly
    chosen incumbent with probability ``capacity / i``.  Taking the first *N*
    records instead -- what a simple counter does -- samples whatever order the
    source file happens to be in, which for Swiss-Prot means ordering correlated
    with accession, and therefore with organism and curation date.  This keeps the
    sample unbiased while visiting each record once and holding only the sample in
    memory.
    """

    __slots__ = ("capacity", "default", "items", "seen", "rng")

    def __init__(self, capacity: dict[str, int], default: int, seed: int) -> None:
        self.capacity = {k.upper(): v for k, v in capacity.items()}
        self.default = default
        self.items: dict[str, list] = {}
        self.seen: Counter[str] = Counter()
        self.rng = random.Random(seed)

    def _limit(self, stratum: str) -> int:
        upper = stratum.upper()
        if upper in self.capacity:
            return self.capacity[upper]
        modality = upper.split(":", 1)[0]
        if modality in self.capacity:
            return self.capacity[modality]
        return self.default

    def add(self, stratum: str, item) -> bool:
        """Offer ``item``; returns True if it is currently in the sample."""
        limit = self._limit(stratum)
        bucket = self.items.setdefault(stratum, [])
        self.seen[stratum] += 1
        if limit <= 0 or len(bucket) < limit:
            bucket.append(item)
            return True
        # Capacity reached: replace an incumbent with the correct probability.
        index = self.rng.randrange(self.seen[stratum])
        if index < limit:
            bucket[index] = item
            return True
        return False

    def total(self) -> int:
        return sum(len(v) for v in self.items.values())

    def drain(self) -> list:
        out: list = []
        for bucket in self.items.values():
            out.extend(bucket)
        return out

    def report(self) -> dict[str, dict[str, int]]:
        return {
            stratum: {"kept": len(bucket), "seen": int(self.seen[stratum])}
            for stratum, bucket in sorted(self.items.items())
        }


def _truncate_sequence(sequence: str, limit: int, rng: random.Random) -> str:
    """Take a window of at most ``limit`` residues.

    Long records are windowed at a random offset rather than always truncated from
    the N-terminus / 5' end, so the model sees interior residues too.  The offset
    is drawn once per example, which also acts as mild augmentation across epochs
    when ``both_directions`` produces two examples from one record.
    """
    if len(sequence) <= limit:
        return sequence
    start = rng.randrange(0, len(sequence) - limit + 1)
    return sequence[start : start + limit]


def build_dataset(
    inputs: Iterable[str | Path],
    out_dir: str | Path,
    config: BuildConfig | None = None,
    *,
    tokenizer: Tokenizer | None = None,
    progress_every: int = 100_000,
) -> dict[str, object]:
    """Build a packed corpus from one or more FASTA files.

    Writes ``{split}.{tokens,mask,docid}.bin``, ``tokenizer.json``,
    ``manifest.json`` and ``records.jsonl`` (the held-out records, kept in full so
    that evaluation can score against the true description and sequence) into
    ``out_dir``.
    """
    config = config or BuildConfig()
    tokenizer = tokenizer or Tokenizer()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(config.seed)

    seen: set[str] = set()
    stats = Counter()
    reservoir = _StratifiedReservoir(config.quota, config.default_quota, config.seed)

    for path in inputs:
        log.info("scanning %s", path)
        for header_raw, sequence in iter_fasta(path, limit=config.limit):
            stats["seen"] += 1
            if stats["seen"] % progress_every == 0:
                log.info("  %d records scanned, %d sampled", stats["seen"], reservoir.total())
            if len(sequence) < config.min_sequence_chars:
                stats["too_short"] += 1
                continue
            parsed = parse_header(header_raw)
            if config.require_structured_header and not parsed.is_structured:
                stats["unstructured_header"] += 1
                continue
            modality = detect_modality(sequence, hint=parsed.biotype)
            if modality is None or modality is Modality.TEXT:
                stats["ambiguous_modality"] += 1
                continue
            if config.transcribe_rna and is_rna_biotype(parsed.biotype):
                if modality is Modality.DNA:
                    sequence = transcribe(sequence)
                    stats["transcribed"] += 1
                modality = Modality.RNA
            description = parsed.render()
            if len(description) < config.min_description_chars:
                stats["no_description"] += 1
                continue
            if config.dedup:
                key = hashlib.blake2b(
                    sequence.encode("ascii", "replace"), digest_size=12
                ).hexdigest()
                if key in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(key)
            record = Record(
                header=parsed,
                sequence=sequence,
                modality=modality,
                description=description[: config.max_description_chars],
            )
            biotype = (parsed.biotype or "none").strip().lower().replace("_", " ")
            stratum = (
                modality.value
                if config.stratify == "modality"
                else f"{modality.value}:{biotype}"
            )
            if reservoir.add(stratum, record):
                stats["kept"] += 1
            else:
                stats["not_sampled"] += 1
            if config.max_records and reservoir.total() >= config.max_records:
                log.info("reached max_records=%d, stopping scan", config.max_records)
                break
        if config.max_records and reservoir.total() >= config.max_records:
            break

    records = reservoir.drain()
    if not records:
        raise RuntimeError(f"no usable records found in {list(inputs)!r}")

    per_modality = Counter(r.modality.value for r in records)
    strata = reservoir.report()
    log.info("sampled %d records: %s", len(records), dict(per_modality))

    # --- split -------------------------------------------------------------
    record_strata = [f"{r.modality.value}:{(r.header.biotype or 'none').lower()}" for r in records]
    if config.cluster_split:
        log.info("clustering %d records for a homology-aware split", len(records))
        cluster_ids = cluster_records(
            [r.sequence for r in records],
            modalities=[r.modality for r in records],
            seed=config.seed,
        )
        n_clusters = int(cluster_ids.max()) + 1
        log.info("  %d clusters (%.2f records/cluster)", n_clusters, len(records) / n_clusters)
    else:
        cluster_ids = np.arange(len(records), dtype=np.int64)
        n_clusters = len(records)
    assignment = split_clusters(
        cluster_ids,
        val_fraction=config.val_fraction,
        test_fraction=config.test_fraction,
        seed=config.seed,
        strata=record_strata,
    )

    # --- pack --------------------------------------------------------------
    split_names = {0: "train", 1: "val", 2: "test"}
    packer_stack = ExitStack()
    packers = {
        name: packer_stack.enter_context(
            _BlockPacker(out_dir, name, config.block_size, tokenizer.pad_id)
        )
        for name in split_names.values()
    }
    held_out: list[dict[str, object]] = []

    order = list(range(len(records)))
    rng.shuffle(order)
    tasks = (Task.DESC2SEQ, Task.SEQ2DESC) if config.both_directions else (Task.DESC2SEQ,)

    # Budget: the example must fit in a block together with its markers.
    marker_overhead = 6
    seq_budget = min(
        config.max_sequence_chars,
        config.block_size - marker_overhead - config.min_description_chars,
    )

    for idx in order:
        record = records[idx]
        split = split_names[int(assignment[idx])]
        desc = record.description
        for task in tasks:
            seq = _truncate_sequence(record.sequence, seq_budget, rng)
            room = config.block_size - marker_overhead - len(seq)
            if room < config.min_description_chars:
                stats["dropped_no_room"] += 1
                continue
            tokens, mask = tokenizer.build_example(desc[:room], seq, record.modality, task)
            if tokens.size > config.block_size:
                stats["dropped_too_long"] += 1
                continue
            packers[split].add(tokens, mask)
            stats[f"examples_{split}"] += 1
        if split != "train":
            held_out.append(
                {
                    "split": split,
                    "accession": record.header.accession,
                    "description": desc,
                    "sequence": record.sequence,
                    "modality": record.modality.value,
                    "organism": record.header.organism,
                    "gene": record.header.gene,
                    "biotype": record.header.biotype,
                    "dialect": record.header.dialect,
                    "cluster": int(cluster_ids[idx]),
                }
            )

    manifest_blocks = {}
    packing_stats = {}
    packer_stack.close()
    for name, packer in packers.items():
        manifest_blocks[name] = packer.n_blocks
        total = packer.n_blocks * config.block_size
        packing_stats[name] = {
            "examples": packer.n_examples,
            "tokens": total,
            "target_tokens": packer.n_target_tokens,
            "padding_fraction": (packer.n_pad / total) if total else 0.0,
        }

    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in held_out) + ("\n" if held_out else ""),
        encoding="utf-8",
    )
    tokenizer.save(out_dir / "tokenizer.json")

    manifest: dict[str, object] = {
        "format_version": 2,
        "block_size": config.block_size,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "blocks": manifest_blocks,
        "packing": packing_stats,
        "records": {
            "total_kept": len(records),
            "by_modality": dict(per_modality),
            "by_biotype": dict(
                Counter((r.header.biotype or "none").lower() for r in records)
            ),
            "by_organism": dict(
                Counter(r.header.organism.lower() for r in records if r.header.organism).most_common(
                    40
                )
            ),
            "strata": strata,
            "clusters": n_clusters,
            "largest_cluster": int(np.bincount(cluster_ids).max()),
            "by_split": {
                name: int((assignment == code).sum()) for code, name in split_names.items()
            },
            "held_out_by_modality": {
                name: dict(
                    Counter(
                        r.modality.value
                        for r, a in zip(records, assignment)
                        if int(a) == code
                    )
                )
                for code, name in split_names.items()
            },
        },
        "scan": dict(stats),
        "config": config.to_json(),
        "inputs": [str(p) for p in inputs],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(
        "wrote corpus to %s: %s blocks of %d tokens",
        out_dir,
        manifest_blocks,
        config.block_size,
    )
    return manifest

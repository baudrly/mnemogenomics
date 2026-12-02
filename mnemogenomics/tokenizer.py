"""Character-level, modality-aware tokenizer for interleaved text/biosequence streams.

Design notes
------------
The vocabulary is *fixed and small* (<= 256 entries), which buys three things that
matter for this project:

1. ``encode`` is a single ``numpy`` table lookup over the raw bytes of the input
   (O(n) with no Python-level loop), so corpus preparation is I/O bound rather
   than CPU bound.
2. The identity of every token is known at build time, so decoding can be
   constrained to a modality-specific alphabet (see :attr:`Tokenizer.alphabet_mask`).
   A protein span can only ever emit amino-acid characters, which removes a whole
   class of malformed generations without touching the model.
3. ``uint8`` storage halves the on-disk footprint of a packed corpus relative to
   the ``uint16`` used by nanoGPT-style pipelines.

The stream layout for a training example is::

    [BOS] [TASK] [DESC] <description chars> [SEP] [MODALITY] <sequence chars> [EOS]

for description -> sequence, and the mirror image for sequence -> description.
``[TASK]`` is one of :class:`Task`; ``[MODALITY]`` one of :class:`Modality`.  The
task marker is redundant given the ordering of the markers that follow it, but it
gives the model a single early position that identifies the objective, which
measurably helps the smallest configurations converge.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

__all__ = [
    "Modality",
    "Task",
    "SpecialTokens",
    "Tokenizer",
    "DNA_ALPHABET",
    "RNA_ALPHABET",
    "PROTEIN_ALPHABET",
    "TEXT_ALPHABET",
]


class Modality(str, Enum):
    """Kinds of residue stream the model can emit."""

    DNA = "DNA"
    RNA = "RNA"
    PROTEIN = "PROTEIN"
    TEXT = "TEXT"

    @property
    def marker(self) -> str:
        return f"[{self.value}]"


class Task(str, Enum):
    """Direction of the conditional being modelled."""

    DESC2SEQ = "D2S"
    SEQ2DESC = "S2D"

    @property
    def marker(self) -> str:
        return f"[{self.value}]"


# IUPAC nucleotide codes (including ambiguity codes) and the gap character.
DNA_ALPHABET = "ACGTNRYKMSWBDHV-"
RNA_ALPHABET = "ACGUNRYKMSWBDHV-"
# 20 canonical + B/Z/X ambiguity, J (Leu|Ile), O (pyrrolysine), U (selenocysteine),
# '*' stop and '-' gap.
PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYBZXJOU*-"
# Lower-cased ASCII description alphabet.  Kept deliberately compact: headers are
# normalised to this set during parsing, anything else becomes [UNK].
TEXT_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 .,;:/|()[]{}<>+-_='\"?!%#*&@~^$\\\n"


@dataclass(frozen=True, slots=True)
class SpecialTokens:
    """Literal strings of the reserved tokens, in canonical id order."""

    pad: str = "[PAD]"
    unk: str = "[UNK]"
    bos: str = "[BOS]"
    eos: str = "[EOS]"
    sep: str = "[SEP]"
    desc: str = "[DESC]"
    mask: str = "[MASK]"

    def as_tuple(self) -> tuple[str, ...]:
        return (
            self.pad,
            self.unk,
            self.bos,
            self.eos,
            self.sep,
            self.desc,
            self.mask,
            *(m.marker for m in Modality),
            *(t.marker for t in Task),
        )


SPECIAL = SpecialTokens()

_MODALITY_ALPHABETS: Mapping[Modality, str] = {
    Modality.DNA: DNA_ALPHABET,
    Modality.RNA: RNA_ALPHABET,
    Modality.PROTEIN: PROTEIN_ALPHABET,
    Modality.TEXT: TEXT_ALPHABET,
}


class Tokenizer:
    """Fixed-vocabulary character tokenizer with modality-constrained decoding.

    The vocabulary is deterministic: it is a pure function of the alphabets above,
    so a tokenizer built today is byte-compatible with one built by any other copy
    of this code at the same ``vocab_version``.  ``meta.json`` written next to a
    corpus is therefore a convenience/provenance record, not a requirement.
    """

    vocab_version = 2

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        if vocab is None:
            vocab = self._default_vocab()
        if len(vocab) != len(set(vocab)):
            raise ValueError("vocabulary contains duplicates")
        if len(vocab) > 256:
            raise ValueError(f"vocabulary of {len(vocab)} exceeds the uint8 limit of 256")
        self.vocab: tuple[str, ...] = tuple(vocab)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.vocab)}
        self.itos: dict[int, str] = {i: tok for i, tok in enumerate(self.vocab)}

        missing = [t for t in SPECIAL.as_tuple() if t not in self.stoi]
        if missing:
            raise ValueError(f"vocabulary is missing reserved tokens: {missing}")

        self.pad_id = self.stoi[SPECIAL.pad]
        self.unk_id = self.stoi[SPECIAL.unk]
        self.bos_id = self.stoi[SPECIAL.bos]
        self.eos_id = self.stoi[SPECIAL.eos]
        self.sep_id = self.stoi[SPECIAL.sep]
        self.desc_id = self.stoi[SPECIAL.desc]
        self.mask_id = self.stoi[SPECIAL.mask]
        self.modality_ids: dict[Modality, int] = {m: self.stoi[m.marker] for m in Modality}
        self.task_ids: dict[Task, int] = {t: self.stoi[t.marker] for t in Task}
        self.id_to_modality: dict[int, Modality] = {v: k for k, v in self.modality_ids.items()}
        self.special_ids: frozenset[int] = frozenset(self.stoi[t] for t in SPECIAL.as_tuple())

        self._build_tables()

    # ------------------------------------------------------------------ vocab

    @staticmethod
    def _default_vocab() -> list[str]:
        vocab = list(SPECIAL.as_tuple())
        seen = set(vocab)
        # Deterministic order: specials, then upper-case residues (shared across the
        # nucleic/protein alphabets), then the text alphabet.
        for alphabet in (PROTEIN_ALPHABET, DNA_ALPHABET, RNA_ALPHABET, TEXT_ALPHABET):
            for ch in alphabet:
                if ch not in seen:
                    seen.add(ch)
                    vocab.append(ch)
        return vocab

    def _build_tables(self) -> None:
        """Pre-compute byte->id lookup tables and per-modality legality masks."""
        n = len(self.vocab)
        # Two lookup tables, because sequence data is upper-cased and descriptions
        # are lower-cased; folding case in numpy is cheaper as two tables than as a
        # separate pass over the data.
        upper = np.full(256, self.unk_id, dtype=np.uint8)
        lower = np.full(256, self.unk_id, dtype=np.uint8)
        for tok, idx in self.stoi.items():
            if len(tok) != 1:
                continue
            code = ord(tok)
            if code < 256:
                upper[code] = idx
                lower[code] = idx
        for ch in "abcdefghijklmnopqrstuvwxyz":
            up = ch.upper()
            if up in self.stoi:
                upper[ord(ch)] = self.stoi[up]
            if ch in self.stoi:
                lower[ord(up)] = self.stoi[ch]
        self._upper_table = upper
        self._lower_table = lower

        masks: dict[Modality, np.ndarray] = {}
        for modality, alphabet in _MODALITY_ALPHABETS.items():
            mask = np.zeros(n, dtype=bool)
            for ch in alphabet:
                mask[self.stoi[ch]] = True
            masks[modality] = mask
        self.alphabet_mask: dict[Modality, np.ndarray] = masks

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ----------------------------------------------------------------- encode

    def encode(self, text: str, *, modality: Modality = Modality.TEXT) -> np.ndarray:
        """Encode ``text`` as residues of ``modality`` (vectorised, no Python loop)."""
        raw = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8)
        table = self._lower_table if modality is Modality.TEXT else self._upper_table
        ids = table[raw]
        if modality is Modality.TEXT:
            return ids
        # Residues outside the modality's own alphabet (e.g. 'T' inside an RNA
        # record) collapse to the ambiguity code rather than to [UNK]: it keeps the
        # span decodable and the information loss is the same.
        legal = self.alphabet_mask[modality]
        bad = ~legal[ids]
        if bad.any():
            ids = ids.copy()
            ids[bad] = self.stoi["X" if modality is Modality.PROTEIN else "N"]
        return ids

    def decode(self, ids: Iterable[int], *, skip_special: bool = False) -> str:
        out: list[str] = []
        for i in ids:
            i = int(i)
            if skip_special and i in self.special_ids:
                continue
            out.append(self.itos.get(i, SPECIAL.unk))
        return "".join(out)

    # ------------------------------------------------------- stream assembly

    def build_example(
        self,
        description: str,
        sequence: str,
        modality: Modality,
        task: Task,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble one training example.

        Returns ``(tokens, loss_mask)`` where ``loss_mask[i]`` is True when
        ``tokens[i]`` is a *target* the model should be scored on.  Prompt
        positions are masked out so that the loss is a clean conditional
        log-likelihood rather than a blend of the two directions.
        """
        desc_ids = self.encode(description, modality=Modality.TEXT)
        seq_ids = self.encode(sequence, modality=modality)
        mod_id = self.modality_ids[modality]
        task_id = self.task_ids[task]

        if task is Task.DESC2SEQ:
            head = np.concatenate(
                [
                    np.array([self.bos_id, task_id, self.desc_id], dtype=np.uint8),
                    desc_ids,
                    np.array([self.sep_id, mod_id], dtype=np.uint8),
                ]
            )
            tail = np.concatenate([seq_ids, np.array([self.eos_id], dtype=np.uint8)])
        else:
            head = np.concatenate(
                [
                    np.array([self.bos_id, task_id, mod_id], dtype=np.uint8),
                    seq_ids,
                    np.array([self.sep_id, self.desc_id], dtype=np.uint8),
                ]
            )
            tail = np.concatenate([desc_ids, np.array([self.eos_id], dtype=np.uint8)])

        tokens = np.concatenate([head, tail]).astype(np.uint8)
        mask = np.zeros(tokens.size, dtype=bool)
        mask[head.size :] = True
        return tokens, mask

    def build_prompt(
        self,
        *,
        task: Task,
        modality: Modality,
        description: str | None = None,
        sequence: str | None = None,
    ) -> np.ndarray:
        """Assemble an inference prompt (the ``head`` of :meth:`build_example`)."""
        mod_id = self.modality_ids[modality]
        task_id = self.task_ids[task]
        if task is Task.DESC2SEQ:
            if description is None:
                raise ValueError("DESC2SEQ requires a description")
            return np.concatenate(
                [
                    np.array([self.bos_id, task_id, self.desc_id], dtype=np.uint8),
                    self.encode(description, modality=Modality.TEXT),
                    np.array([self.sep_id, mod_id], dtype=np.uint8),
                ]
            ).astype(np.uint8)
        if sequence is None:
            raise ValueError("SEQ2DESC requires a sequence")
        return np.concatenate(
            [
                np.array([self.bos_id, task_id, mod_id], dtype=np.uint8),
                self.encode(sequence, modality=modality),
                np.array([self.sep_id, self.desc_id], dtype=np.uint8),
            ]
        ).astype(np.uint8)

    def allowed_ids(self, modality: Modality, *, allow_eos: bool = True) -> np.ndarray:
        """Boolean mask over the vocabulary of tokens legal inside a ``modality`` span."""
        mask = self.alphabet_mask[modality].copy()
        if allow_eos:
            mask[self.eos_id] = True
            mask[self.sep_id] = True
        return mask

    # ------------------------------------------------------------------- I/O

    def to_dict(self) -> dict[str, object]:
        return {
            "vocab_version": self.vocab_version,
            "vocab": list(self.vocab),
            "special": {
                "pad": self.pad_id,
                "unk": self.unk_id,
                "bos": self.bos_id,
                "eos": self.eos_id,
                "sep": self.sep_id,
                "desc": self.desc_id,
                "mask": self.mask_id,
            },
            "modalities": {m.value: i for m, i in self.modality_ids.items()},
            "tasks": {t.value: i for t, i in self.task_ids.items()},
            "alphabets": {m.value: a for m, a in _MODALITY_ALPHABETS.items()},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("vocab_version") != cls.vocab_version:
            raise ValueError(
                f"tokenizer at {path} has vocab_version={data.get('vocab_version')!r}, "
                f"this build expects {cls.vocab_version}"
            )
        return cls(vocab=data["vocab"])

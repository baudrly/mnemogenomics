"""mnemogenomics: bidirectional sequence<->description modelling for biological FASTA data.

Public API is re-exported here so that ``import mnemogenomics as mg`` is enough
for library use.  Submodules are imported lazily to keep ``import`` cheap for the
CLI (which only ever needs a subset) and to avoid a hard dependency on torch for
pure data-preparation workflows.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

__version__ = "0.2.0"

_LAZY: dict[str, str] = {
    # tokenizer / data layer (numpy only)
    "Tokenizer": "mnemogenomics.tokenizer",
    "SpecialTokens": "mnemogenomics.tokenizer",
    "Modality": "mnemogenomics.tokenizer",
    "Task": "mnemogenomics.tokenizer",
    "Record": "mnemogenomics.data",
    "iter_fasta": "mnemogenomics.data",
    "parse_header": "mnemogenomics.headers",
    "detect_modality": "mnemogenomics.data",
    "build_dataset": "mnemogenomics.data",
    "PackedDataset": "mnemogenomics.data",
    # model / training (torch)
    "GPTConfig": "mnemogenomics.model",
    "GPT": "mnemogenomics.model",
    "TrainConfig": "mnemogenomics.train",
    "train": "mnemogenomics.train",
    "Generator": "mnemogenomics.generate",
    "GenerationConfig": "mnemogenomics.generate",
    "evaluate": "mnemogenomics.evaluate",
    "embed_records": "mnemogenomics.embed",
}

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mnemogenomics.data import PackedDataset, Record, build_dataset, detect_modality, iter_fasta
    from mnemogenomics.embed import embed_records
    from mnemogenomics.evaluate import evaluate
    from mnemogenomics.generate import GenerationConfig, Generator
    from mnemogenomics.headers import parse_header
    from mnemogenomics.model import GPT, GPTConfig
    from mnemogenomics.tokenizer import Modality, SpecialTokens, Task, Tokenizer
    from mnemogenomics.train import TrainConfig, train

__all__ = ["__version__", *sorted(_LAZY)]


def __getattr__(name: str) -> Any:
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(importlib.import_module(module), name)


def __dir__() -> list[str]:
    return __all__

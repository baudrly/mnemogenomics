"""Generate reference values for the browser runtime, and check it against them.

The browser ships a second implementation of prompt construction, constrained
sampling and likelihood scoring.  Two implementations of the same rules drift,
and in a browser the drift is silent.  This test writes the Python results to
JSON, then runs the *shipped* `web/js` modules under Node (onnxruntime-web works
outside a browser) and fails if any value disagrees.

Skipped automatically when Node or onnxruntime-web is unavailable.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from mnemogenomics.data import detect_modality
from mnemogenomics.export import BundleConfig, export_bundle
from mnemogenomics.generate import GenerationConfig, Generator
from mnemogenomics.model import GPT, GPTConfig
from mnemogenomics.tokenizer import Modality, Task, Tokenizer

REPO = Path(__file__).resolve().parents[1]
PARITY_SCRIPT = REPO / "tests" / "js" / "parity.mjs"
GEOMETRY_SCRIPT = REPO / "tests" / "js" / "geometry.test.mjs"

DESCRIPTIONS = [
    "hemoglobin subunit alpha; protein; gene hba1; organism homo sapiens",
    "transfer rna charged with ala anticodon agc; trna; organism homo sapiens",
    "protein anchored to mitochondrial inner membrane; protein coding",
]
SEQUENCES = {
    Modality.PROTEIN: "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGS",
    Modality.DNA: "ATGTTGAATAGTTCAAGAAAATATGCTTGTCGTTCCCTATTCAGACAAGCGAACG",
    Modality.RNA: "GGGGGUAUAGCUCAGUUGGUAGAGCGCUGCCUUUGCAAGGCAGAUGUCAGCGGUUCGAGUCC",
}


def _node_available() -> bool:
    if shutil.which("node") is None:
        return False
    check = subprocess.run(
        ["node", "--input-type=module", "-e", "import('onnxruntime-web').then(()=>0)"],
        capture_output=True,
        cwd=REPO,
    )
    return check.returncode == 0


def _build_reference(model: GPT, tokenizer: Tokenizer) -> dict:
    generator = Generator(model, tokenizer, device="cpu")
    reference: dict = {"vocab_size": tokenizer.vocab_size}

    reference["prompts"] = []
    for description in DESCRIPTIONS:
        for modality in (Modality.PROTEIN, Modality.DNA, Modality.RNA):
            ids = tokenizer.build_prompt(
                task=Task.DESC2SEQ, modality=modality, description=description
            )
            reference["prompts"].append(
                {
                    "task": Task.DESC2SEQ.value,
                    "modality": modality.value,
                    "description": description,
                    "sequence": None,
                    "ids": ids.tolist(),
                }
            )
    for modality, sequence in SEQUENCES.items():
        ids = tokenizer.build_prompt(
            task=Task.SEQ2DESC, modality=modality, sequence=sequence
        )
        reference["prompts"].append(
            {
                "task": Task.SEQ2DESC.value,
                "modality": modality.value,
                "description": None,
                "sequence": sequence,
                "ids": ids.tolist(),
            }
        )

    reference["encodings"] = [
        {
            "text": "Hemoglobin Subunit Alpha; gene HBA1",
            "modality": "TEXT",
            "ids": tokenizer.encode(
                "Hemoglobin Subunit Alpha; gene HBA1".lower(), modality=Modality.TEXT
            ).tolist(),
        },
        {
            "text": "acgtacgtnACGU",
            "modality": "DNA",
            "ids": tokenizer.encode("acgtacgtnACGU".upper(), modality=Modality.DNA).tolist(),
        },
        {
            "text": "mkwvtfisllllfssayS",
            "modality": "PROTEIN",
            "ids": tokenizer.encode(
                "mkwvtfisllllfssayS".upper(), modality=Modality.PROTEIN
            ).tolist(),
        },
    ]

    reference["detect"] = [
        {"sequence": sequence, "expected": (detect_modality(sequence.upper()) or None)}
        for sequence in [
            SEQUENCES[Modality.PROTEIN],
            SEQUENCES[Modality.DNA],
            SEQUENCES[Modality.RNA],
            "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT",
        ]
    ]
    for entry in reference["detect"]:
        entry["expected"] = entry["expected"].value if entry["expected"] else None

    reference["alphabet_masks"] = [
        {
            "modality": modality.value,
            "allow_stop": allow_stop,
            "mask": tokenizer.allowed_ids(modality, allow_eos=allow_stop).astype(int).tolist(),
        }
        for modality in (Modality.PROTEIN, Modality.DNA, Modality.RNA, Modality.TEXT)
        for allow_stop in (True, False)
    ]

    reference["logits"] = []
    for description in DESCRIPTIONS[:2]:
        ids = tokenizer.build_prompt(
            task=Task.DESC2SEQ, modality=Modality.PROTEIN, description=description
        )
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(ids.astype(np.int64))[None])
        reference["logits"].append(
            {"ids": ids.tolist(), "last_logits": logits[0, -1].tolist()}
        )

    reference["greedy"] = []
    for modality in (Modality.PROTEIN, Modality.DNA, Modality.RNA):
        config = GenerationConfig(
            max_new_tokens=48,
            min_new_tokens=24,
            greedy=True,
            repetition_penalty=1.0,
            constrain_alphabet=True,
            top_p=0.0,
            top_k=0,
        )
        result = generator.synthesise(DESCRIPTIONS[0], modality=modality, config=config)[0]
        reference["greedy"].append(
            {
                "task": Task.DESC2SEQ.value,
                "modality": modality.value,
                "text": DESCRIPTIONS[0],
                "max_new_tokens": 48,
                "min_new_tokens": 24,
                "constrain": True,
                "text_out": result.text,
                "mean_logprob": result.mean_logprob,
            }
        )
    config = GenerationConfig(
        max_new_tokens=48,
        min_new_tokens=24,
        greedy=True,
        repetition_penalty=1.0,
        constrain_alphabet=True,
        top_p=0.0,
        top_k=0,
    )
    result = generator.describe(
        SEQUENCES[Modality.PROTEIN], modality=Modality.PROTEIN, config=config
    )[0]
    reference["greedy"].append(
        {
            "task": Task.SEQ2DESC.value,
            "modality": Modality.PROTEIN.value,
            "text": SEQUENCES[Modality.PROTEIN],
            "max_new_tokens": 48,
            "min_new_tokens": 24,
            "constrain": True,
            "text_out": result.text,
            "mean_logprob": result.mean_logprob,
        }
    )

    reference["constraint_checks"] = [
        {"modality": modality.value, "text": DESCRIPTIONS[0]}
        for modality in (Modality.PROTEIN, Modality.DNA, Modality.RNA)
    ]

    reference["scores"] = []
    for task in (Task.DESC2SEQ, Task.SEQ2DESC):
        for modality, sequence in SEQUENCES.items():
            score = generator.score(
                [(DESCRIPTIONS[0], sequence, modality)], task=task, length_normalise=True
            )[0]
            reference["scores"].append(
                {
                    "task": task.value,
                    "modality": modality.value,
                    "description": DESCRIPTIONS[0],
                    "sequence": sequence,
                    "logprob": float(score),
                }
            )

    candidates = [
        "protein; organism homo sapiens",
        "transfer rna charged with ala anticodon agc; trna",
        "long noncoding rna; lncrna",
        "protein coding; gene; organism saccharomyces cerevisiae",
    ]
    null_inputs = [(sequence, modality) for modality, sequence in SEQUENCES.items()]
    calibration = generator.calibrate_candidates(candidates, null_inputs)
    reference["calibration"] = {
        "candidates": candidates,
        "null_inputs": [[sequence, modality.value] for sequence, modality in null_inputs],
        "logp": [float(v) for v in calibration],
    }

    reference["classification"] = []
    for modality, sequence in SEQUENCES.items():
        scores = generator.classify(
            sequence, candidates, modality=modality, calibration=calibration
        )
        order = np.argsort(-scores)
        reference["classification"].append(
            {
                "modality": modality.value,
                "sequence": sequence,
                "candidates": candidates,
                "ranking": [candidates[int(i)] for i in order],
                "scores": [float(scores[int(i)]) for i in order],
            }
        )
    return reference


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """A small trained-ish model, exported exactly as the demo consumes it."""
    torch.manual_seed(0)
    tokenizer = Tokenizer()
    model = GPT(
        GPTConfig(
            block_size=192,
            vocab_size=tokenizer.vocab_size,
            n_layer=2,
            n_head=4,
            n_kv_head=2,
            n_embd=48,
            dropout=0.0,
        )
    )
    # A few steps of training on one batch, so the distribution is not uniform
    # and a greedy decode is a meaningful thing to compare.
    optimizer = model.configure_optimizers(0.0, 3e-3, (0.9, 0.95), "cpu")
    batch = torch.randint(0, tokenizer.vocab_size, (4, 96))
    for _ in range(30):
        _, loss = model(batch, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()

    out = tmp_path_factory.mktemp("bundle")
    export_bundle(model, tokenizer, out, config=BundleConfig(include_cached=True))
    reference = _build_reference(model, tokenizer)
    (out / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    return out


def test_reference_is_self_consistent(bundle):
    """Guards the generator itself before blaming the JavaScript."""
    reference = json.loads((bundle / "reference.json").read_text(encoding="utf-8"))
    assert reference["vocab_size"] > 50
    assert reference["prompts"] and reference["greedy"] and reference["scores"]
    for entry in reference["greedy"]:
        assert len(entry["text_out"]) >= 24
        assert entry["mean_logprob"] <= 0
    for entry in reference["classification"]:
        assert len(entry["ranking"]) == len(entry["candidates"])


@pytest.mark.skipif(not _node_available(), reason="node with onnxruntime-web is unavailable")
def test_browser_runtime_matches_python(bundle):
    result = subprocess.run(
        ["node", str(PARITY_SCRIPT), str(bundle), str(bundle / "reference.json")],
        capture_output=True,
        text=True,
        cwd=REPO,
        timeout=900,
    )
    print(result.stdout[-6000:])
    if result.returncode != 0:
        print(result.stderr[-4000:])
    assert result.returncode == 0, "browser runtime diverged from the Python implementation"
    assert "all parity checks passed" in result.stdout


def _three_available() -> bool:
    if shutil.which("node") is None:
        return False
    check = subprocess.run(
        ["node", "--input-type=module", "-e", "import('three').then(()=>0)"],
        capture_output=True,
        cwd=REPO,
    )
    return check.returncode == 0


@pytest.mark.skipif(not _three_available(), reason="node with three.js is unavailable")
def test_structure_geometry():
    """The 3D geometry cannot be eyeballed in CI, so its maths is asserted."""
    result = subprocess.run(
        ["node", str(GEOMETRY_SCRIPT)], capture_output=True, text=True, cwd=REPO, timeout=300
    )
    print(result.stdout[-4000:])
    if result.returncode != 0:
        print(result.stderr[-2000:])
    assert result.returncode == 0
    assert "all geometry checks passed" in result.stdout

#!/usr/bin/env python3
"""The three experiments that back the paper's claims beyond the main run.

``sweep``     train a ladder of model sizes on an identical token budget
``leakage``   train the same model on a homology-aware and on a random split
``surface``   map generation quality over the (temperature, top-p) grid

Each writes a JSON artefact that ``scripts/make_figures.py`` turns into a figure,
so no number in the paper is transcribed by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("experiments")

#: The size ladder.  Width and depth grow together, roughly at a constant
#: aspect ratio, which is the usual way to keep a scaling comparison honest.
LADDER = [
    {"name": "xs", "n_layer": 2, "n_embd": 64, "n_head": 4, "n_kv_head": 2},
    {"name": "s", "n_layer": 4, "n_embd": 128, "n_head": 4, "n_kv_head": 2},
    {"name": "m", "n_layer": 6, "n_embd": 192, "n_head": 6, "n_kv_head": 3},
    {"name": "l", "n_layer": 8, "n_embd": 256, "n_head": 8, "n_kv_head": 4},
]


def _train_config(**overrides):
    from mnemogenomics.train import TrainConfig

    base = dict(
        batch_size=12,
        gradient_accumulation_steps=2,
        learning_rate=1.5e-3,
        warmup_iters=150,
        min_lr_ratio=0.08,
        eval_interval=100,
        eval_iters=16,
        log_interval=50,
        num_threads=2,
        dropout=0.0,
        weight_decay=0.1,
    )
    base.update(overrides)
    return TrainConfig(**base)


# ------------------------------------------------------------------- sweep


def run_sweep(args: argparse.Namespace) -> int:
    from mnemogenomics.train import train

    # Merge with any previous invocation, so `--only m l` resumes a ladder
    # rather than discarding the sizes already trained.
    summary = Path(args.runs) / "sweep.json"
    results = []
    if summary.exists():
        try:
            results = json.loads(summary.read_text(encoding="utf-8")).get("runs", [])
        except json.JSONDecodeError:
            log.warning("could not parse %s; starting the ladder afresh", summary)
    selected = set(args.only or [])
    if selected:
        results = [r for r in results if r["name"] not in selected]
    for entry in LADDER:
        if args.only and entry["name"] not in args.only:
            continue
        out_dir = Path(args.runs) / f"sweep-{entry['name']}"
        tokens_per_iter = 12 * 2 * (args.block_size - 1)
        max_iters = max(1, round(args.token_budget / tokens_per_iter))
        log.info(
            "=== %s: %d layers, width %d, %d iterations (%.1fM tokens)",
            entry["name"],
            entry["n_layer"],
            entry["n_embd"],
            max_iters,
            max_iters * tokens_per_iter / 1e6,
        )
        config = _train_config(
            data_dir=args.data,
            out_dir=str(out_dir),
            n_layer=entry["n_layer"],
            n_embd=entry["n_embd"],
            n_head=entry["n_head"],
            n_kv_head=entry["n_kv_head"],
            max_iters=max_iters,
            lr_decay_iters=max_iters,
        )
        started = time.perf_counter()
        outcome = train(config)
        results.append(
            {
                "name": entry["name"],
                **entry,
                "max_iters": max_iters,
                "tokens": max_iters * tokens_per_iter,
                "best_val_loss": outcome["best_val_loss"],
                "seconds": time.perf_counter() - started,
            }
        )
        ordered = sorted(
            results, key=lambda r: [e["name"] for e in LADDER].index(r["name"])
        )
        summary.write_text(
            json.dumps({"token_budget": args.token_budget, "runs": ordered}, indent=2),
            encoding="utf-8",
        )
    log.info("sweep complete")
    return 0


# ----------------------------------------------------------------- leakage


def run_leakage(args: argparse.Namespace) -> int:
    """Quantify how optimistic a random split is, holding everything else fixed.

    Both arms see the same records, the same tokenizer, the same model and the
    same schedule; the only difference is whether the validation records were
    chosen as whole homology clusters or uniformly at random.  The gap between
    the two reported validation losses is the amount by which a random split
    flatters a model on a sequence corpus.
    """
    from mnemogenomics.data import BuildConfig, build_dataset
    from mnemogenomics.train import train

    arms = []
    for cluster_split in (True, False):
        tag = "cluster" if cluster_split else "random"
        data_dir = Path(args.workdir) / f"corpus-{tag}"
        if not (data_dir / "manifest.json").exists() or args.rebuild:
            if data_dir.exists():
                shutil.rmtree(data_dir)
            log.info("building the %s-split corpus", tag)
            build_dataset(
                args.inputs,
                data_dir,
                BuildConfig(
                    block_size=args.block_size,
                    max_sequence_chars=args.max_sequence_chars,
                    max_description_chars=140,
                    val_fraction=0.03,
                    test_fraction=0.0,
                    cluster_split=cluster_split,
                    quota={"PROTEIN": args.protein_quota, "DNA": args.dna_quota},
                    default_quota=args.default_quota,
                    seed=args.seed,
                ),
            )
        out_dir = Path(args.runs) / f"leakage-{tag}"
        tokens_per_iter = 12 * 2 * (args.block_size - 1)
        max_iters = max(1, round(args.token_budget / tokens_per_iter))
        log.info("=== %s split: %d iterations", tag, max_iters)
        config = _train_config(
            data_dir=str(data_dir),
            out_dir=str(out_dir),
            n_layer=4,
            n_embd=128,
            n_head=4,
            n_kv_head=2,
            max_iters=max_iters,
            lr_decay_iters=max_iters,
        )
        outcome = train(config)
        metrics = [
            json.loads(line)
            for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        arms.append(
            {
                "cluster_split": cluster_split,
                "val_loss": outcome["best_val_loss"],
                "perplexity": math.exp(outcome["best_val_loss"]),
                "metrics": metrics,
                "records": manifest["records"],
                "max_iters": max_iters,
            }
        )

    honest = next(a["val_loss"] for a in arms if a["cluster_split"])
    naive = next(a["val_loss"] for a in arms if not a["cluster_split"])
    payload = {
        "arms": arms,
        "gap_nats": honest - naive,
        "relative_optimism": (honest - naive) / naive,
        "token_budget": args.token_budget,
    }
    out = Path(args.runs) / "ablation.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info(
        "random split reports %.4f, homology-aware split reports %.4f (%.1f%% optimistic)",
        naive,
        honest,
        payload["relative_optimism"] * 100,
    )
    return 0


# ----------------------------------------------------------------- surface


def run_surface(args: argparse.Namespace) -> int:
    """Map generation quality over the decoding grid."""
    from mnemogenomics.evaluate import _jensen_shannon, _kmer_frequencies, load_records
    from mnemogenomics.generate import GenerationConfig, Generator
    from mnemogenomics.tokenizer import DNA_ALPHABET, PROTEIN_ALPHABET, RNA_ALPHABET, Modality
    from mnemogenomics.train import load_checkpoint

    alphabets = {
        Modality.DNA: DNA_ALPHABET,
        Modality.RNA: RNA_ALPHABET,
        Modality.PROTEIN: PROTEIN_ALPHABET,
    }
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device="cpu")
    generator = Generator(model, tokenizer, device="cpu")
    records = load_records(Path(args.data) / "records.jsonl", split="val")
    rng = np.random.default_rng(args.seed)
    usable = [r for r in records if len(r.description) >= 8 and len(r.sequence) >= 24]
    prompts = [usable[i] for i in rng.choice(len(usable), size=min(args.n_prompts, len(usable)), replace=False)]

    temperatures = [round(t, 3) for t in np.linspace(args.t_min, args.t_max, args.t_steps)]
    top_ps = [round(p, 3) for p in np.linspace(args.p_min, args.p_max, args.p_steps)]

    shape = (len(temperatures), len(top_ps))
    mean_logprob = np.zeros(shape)
    distinct = np.zeros(shape)
    kmer = np.zeros(shape)
    validity = np.zeros(shape)
    reference = {
        modality: [r.sequence for r in records if r.modality is modality]
        for modality in alphabets
    }

    total = shape[0] * shape[1]
    done = 0
    for i, temperature in enumerate(temperatures):
        for j, top_p in enumerate(top_ps):
            config = GenerationConfig(
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=16,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.0,
                constrain_alphabet=True,
                seed=args.seed,
            )
            texts, scores, valid = [], [], []
            by_modality: dict[Modality, list[str]] = {m: [] for m in alphabets}
            for record in prompts:
                result = generator.synthesise(
                    record.description, modality=record.modality, config=config
                )[0]
                texts.append(result.text)
                scores.append(result.mean_logprob)
                by_modality[record.modality].append(result.text)
                legal = set(alphabets[record.modality])
                valid.append(
                    float(np.mean([c in legal for c in result.text])) if result.text else 0.0
                )
            mean_logprob[i, j] = float(np.mean(scores))
            distinct[i, j] = len(set(texts)) / max(len(texts), 1)
            validity[i, j] = float(np.mean(valid))
            divergences = []
            for modality, generated in by_modality.items():
                if not generated or not reference[modality]:
                    continue
                alphabet = alphabets[modality]
                p = _kmer_frequencies(generated, 2, alphabet)
                q = _kmer_frequencies(reference[modality][:400], 2, alphabet)
                if p and q:
                    divergences.append(_jensen_shannon(p, q))
            kmer[i, j] = float(np.mean(divergences)) if divergences else float("nan")
            done += 1
            log.info(
                "T=%.2f p=%.2f  logp %.3f  distinct %.2f  JS %.3f   [%d/%d]",
                temperature,
                top_p,
                mean_logprob[i, j],
                distinct[i, j],
                kmer[i, j],
                done,
                total,
            )

    payload = {
        "temperatures": temperatures,
        "top_ps": top_ps,
        "mean_logprob": mean_logprob.tolist(),
        "distinct_fraction": distinct.tolist(),
        "kmer_js": kmer.tolist(),
        "residue_validity": validity.tolist(),
        "n_prompts": len(prompts),
        "max_new_tokens": args.max_new_tokens,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("wrote %s", args.out)
    return 0


# ------------------------------------------------------------------ parser


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--verbose", action="count", default=1)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sweep", help="train a ladder of model sizes")
    p.add_argument("--data", default="data/mixed")
    p.add_argument("--runs", default="runs")
    p.add_argument("--token-budget", type=int, default=6_000_000)
    p.add_argument("--block-size", type=int, default=320)
    p.add_argument("--only", nargs="*", default=None)
    p.set_defaults(func=run_sweep)

    p = sub.add_parser("leakage", help="homology-aware vs. random split")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--workdir", default="data")
    p.add_argument("--runs", default="runs")
    p.add_argument("--token-budget", type=int, default=5_000_000)
    p.add_argument("--block-size", type=int, default=320)
    p.add_argument("--max-sequence-chars", type=int, default=200)
    p.add_argument("--protein-quota", type=int, default=20000)
    p.add_argument("--dna-quota", type=int, default=5000)
    p.add_argument("--default-quota", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=run_leakage)

    p = sub.add_parser("surface", help="map the decoding grid")
    p.add_argument("-m", "--checkpoint", required=True)
    p.add_argument("--data", default="data/mixed")
    p.add_argument("-o", "--out", default="runs/main/surface.json")
    p.add_argument("--n-prompts", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=120)
    p.add_argument("--t-min", type=float, default=0.3)
    p.add_argument("--t-max", type=float, default=1.3)
    p.add_argument("--t-steps", type=int, default=6)
    p.add_argument("--p-min", type=float, default=0.5)
    p.add_argument("--p-max", type=float, default=1.0)
    p.add_argument("--p-steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=run_surface)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

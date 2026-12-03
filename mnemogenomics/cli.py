"""Command-line interface: ``mnemogenomics <subcommand>``.

Subcommands
-----------
``prepare``   build a packed corpus from FASTA files
``train``     train a model on a packed corpus
``generate``  sample from a checkpoint (both directions)
``classify``  zero-shot label a sequence against candidate descriptions
``evaluate``  run the evaluation suite and write a JSON report
``embed``     extract representations and write a projection bundle
``export``    export ONNX graphs and the web bundle
``inspect``   summarise a corpus or a checkpoint
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = ["main", "build_parser"]


def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING if verbosity <= 0 else (logging.INFO if verbosity == 1 else logging.DEBUG)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# --------------------------------------------------------------------- prepare


def _cmd_prepare(args: argparse.Namespace) -> int:
    from mnemogenomics.data import BuildConfig, build_dataset

    quota: dict[str, int] = {}
    for item in args.quota or []:
        name, _, value = item.partition("=")
        if not value.isdigit():
            raise SystemExit(f"--quota expects STRATUM=COUNT, got {item!r}")
        quota[name.upper()] = int(value)

    config = BuildConfig(
        block_size=args.block_size,
        max_sequence_chars=args.max_sequence_chars,
        min_sequence_chars=args.min_sequence_chars,
        max_description_chars=args.max_description_chars,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        both_directions=not args.single_direction,
        limit=args.limit_per_file,
        seed=args.seed,
        dedup=not args.no_dedup,
        cluster_split=not args.no_cluster_split,
        require_structured_header=args.require_structured_header,
        quota=quota,
        default_quota=args.default_quota,
        stratify=args.stratify,
        transcribe_rna=not args.no_transcribe_rna,
        max_records=args.max_records,
    )
    manifest = build_dataset(args.inputs, args.out_dir, config)
    print(json.dumps(manifest["records"], indent=2))
    print(json.dumps(manifest["packing"], indent=2))
    return 0


# ----------------------------------------------------------------------- train


def _cmd_train(args: argparse.Namespace) -> int:
    from mnemogenomics.train import TrainConfig, train

    overrides: dict[str, Any] = {}
    for item in args.set or []:
        key, _, raw = item.partition("=")
        if not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        overrides[key] = _coerce(raw)

    fields = TrainConfig.__dataclass_fields__
    unknown = sorted(set(overrides) - set(fields))
    if unknown:
        raise SystemExit(f"unknown training options: {', '.join(unknown)}")

    config = TrainConfig(data_dir=args.data_dir, out_dir=args.out_dir)
    if args.config:
        payload = json.loads(Path(args.config).read_text(encoding="utf-8"))
        payload = payload.get("train", payload)
        for key, value in payload.items():
            if key in fields:
                setattr(config, key, value)
    for key, value in overrides.items():
        setattr(config, key, value)
    config.data_dir = args.data_dir
    config.out_dir = args.out_dir

    result = train(config)
    print(json.dumps(result, indent=2))
    return 0


def _coerce(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


# -------------------------------------------------------------------- generate


def _load(args: argparse.Namespace):
    from mnemogenomics.generate import Generator
    from mnemogenomics.train import load_checkpoint

    model, tokenizer, payload = load_checkpoint(args.checkpoint, device=args.device)
    return Generator(model, tokenizer, device=args.device), model, tokenizer, payload


def _cmd_generate(args: argparse.Namespace) -> int:
    from mnemogenomics.data import detect_modality
    from mnemogenomics.generate import GenerationConfig
    from mnemogenomics.tokenizer import Modality

    generator, _, _, _ = _load(args)
    config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        constrain_alphabet=not args.unconstrained,
        seed=args.seed,
        greedy=args.greedy,
    )
    text = args.text
    if text == "-":
        text = sys.stdin.read().strip()
    elif text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8").strip()

    direction = args.direction
    if direction == "auto":
        guess = detect_modality(text.upper())
        direction = "seq2desc" if guess is not None and len(text) >= 24 else "desc2seq"
        print(f"# auto-detected direction: {direction}", file=sys.stderr)

    if direction == "desc2seq":
        modality = Modality(args.modality.upper())
        results = generator.synthesise(
            text, modality=modality, config=config, num_samples=args.num_samples
        )
    else:
        modality = Modality(args.modality.upper()) if args.modality != "auto" else None
        results = generator.describe(
            text, modality=modality, config=config, num_samples=args.num_samples
        )

    for i, result in enumerate(results, start=1):
        if args.fasta and direction == "desc2seq":
            print(f">mnemogenomics_{i} {text[:80]} mean_logprob={result.mean_logprob:.4f}")
            for offset in range(0, len(result.text), 60):
                print(result.text[offset : offset + 60])
        else:
            print(f"# sample {i}  mean_logprob={result.mean_logprob:.4f}  finished={result.finished}")
            print(result.text)
    return 0


# -------------------------------------------------------------------- classify


def _cmd_classify(args: argparse.Namespace) -> int:
    from mnemogenomics.data import detect_modality
    from mnemogenomics.tokenizer import Modality

    generator, _, _, _ = _load(args)
    sequence = args.sequence
    if sequence.startswith("@"):
        sequence = Path(sequence[1:]).read_text(encoding="utf-8").strip()
    sequence = "".join(sequence.split())

    candidates = list(args.candidates)
    if args.candidates_file:
        candidates += [
            line.strip()
            for line in Path(args.candidates_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if len(candidates) < 2:
        raise SystemExit("provide at least two candidate descriptions")

    modality = (
        Modality(args.modality.upper())
        if args.modality != "auto"
        else (detect_modality(sequence.upper()) or Modality.PROTEIN)
    )
    scores = generator.classify(sequence, candidates, modality=modality)
    order = scores.argsort()[::-1]
    print(f"# modality: {modality.value}")
    for rank, i in enumerate(order, start=1):
        print(f"{rank:3d}  {scores[i]:+.4f}  {candidates[i]}")
    return 0


# -------------------------------------------------------------------- evaluate


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from mnemogenomics.evaluate import EvalConfig, evaluate

    _, model, tokenizer, _ = _load(args)
    config = EvalConfig(
        max_perplexity_records=args.max_perplexity_records,
        classification_records=args.classification_records,
        retrieval_pool=args.retrieval_pool,
        retrieval_queries=args.retrieval_queries,
        generation_prompts=args.generation_prompts,
        generation_tokens=args.generation_tokens,
        calibration_blocks=args.calibration_blocks,
        seed=args.seed,
        sections=tuple(args.sections),
    )
    report = evaluate(
        model, tokenizer, args.data_dir, device=args.device, config=config, split=args.split
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    if "perplexity" in report:
        for direction in ("desc2seq", "seq2desc"):
            entry = report["perplexity"].get(direction)
            if entry:
                print(f"  {direction}: ppl {entry['perplexity']:.3f}")
    for name, entry in report.get("classification", {}).items():
        print(
            f"  {name}: acc {entry['accuracy']:.3f} "
            f"(majority {entry['chance_majority']:.3f}, {len(entry['labels'])} labels)"
        )
    return 0


# ----------------------------------------------------------------------- embed


def _cmd_embed(args: argparse.Namespace) -> int:
    from mnemogenomics.embed import embed_records, write_embedding_bundle
    from mnemogenomics.evaluate import load_records

    _, model, tokenizer, _ = _load(args)
    records = load_records(Path(args.data_dir) / "records.jsonl", split=args.split)
    if args.limit:
        records = records[: args.limit]
    embeddings = embed_records(
        model, tokenizer, records, device=args.device, side=args.side, batch_size=args.batch_size
    )
    info = write_embedding_bundle(args.out, embeddings, seed=args.seed)
    print(json.dumps(info, indent=2))
    print(f"wrote {args.out} ({len(embeddings)} vectors)")
    return 0


# ---------------------------------------------------------------------- export


def _cmd_export(args: argparse.Namespace) -> int:
    from mnemogenomics.export import BundleConfig, export_bundle

    _, model, tokenizer, payload = _load(args)
    metrics = payload.get("metrics", {})
    if args.report and Path(args.report).exists():
        metrics = {
            "training": metrics,
            "evaluation": json.loads(Path(args.report).read_text(encoding="utf-8")),
        }
    manifest = export_bundle(
        model,
        tokenizer,
        args.out_dir,
        config=BundleConfig(
            include_cached=not args.no_cache_graph,
            quantise=args.quantise,
            precision=args.precision,
        ),
        metrics=metrics,
        embedding_bundle=args.embeddings,
    )
    print(json.dumps(manifest["verification"], indent=2))
    return 0


# --------------------------------------------------------------------- inspect


def _cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if target.is_dir():
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        print(json.dumps(manifest, indent=2))
        return 0
    import torch

    payload = torch.load(target, map_location="cpu", weights_only=False)
    summary = {
        "iter": payload.get("iter"),
        "best_val_loss": payload.get("best_val_loss"),
        "model_args": payload.get("model_args"),
        "metrics": payload.get("metrics"),
        "parameters": sum(v.numel() for v in payload["model"].values()),
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemogenomics",
        description="Bidirectional sequence<->description modelling for FASTA data.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=1)
    parser.add_argument("-q", "--quiet", dest="verbose", action="store_const", const=0)
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare
    p = sub.add_parser("prepare", help="build a packed corpus from FASTA files")
    p.add_argument("inputs", nargs="+", help="FASTA files (.fa/.fasta/.gz)")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--max-sequence-chars", type=int, default=384)
    p.add_argument("--min-sequence-chars", type=int, default=16)
    p.add_argument("--max-description-chars", type=int, default=180)
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--test-fraction", type=float, default=0.02)
    p.add_argument("--single-direction", action="store_true")
    p.add_argument("--limit-per-file", type=int, default=None)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--quota", action="append", metavar="STRATUM=N",
                   help="cap for a stratum (RNA:lncrna) or a modality (PROTEIN)")
    p.add_argument("--default-quota", type=int, default=0,
                   help="cap applied to strata without an explicit --quota")
    p.add_argument("--stratify", choices=("modality", "modality+biotype"),
                   default="modality+biotype")
    p.add_argument("--no-transcribe-rna", action="store_true",
                   help="keep ncRNA records in the DNA alphabet")
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--no-cluster-split", action="store_true")
    p.add_argument("--require-structured-header", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    p.set_defaults(func=_cmd_prepare)

    # train
    p = sub.add_parser("train", help="train a model")
    p.add_argument("-d", "--data-dir", required=True)
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("-c", "--config", help="JSON file with a 'train' object")
    p.add_argument("--set", action="append", metavar="KEY=VALUE")
    p.set_defaults(func=_cmd_train)

    def _add_checkpoint(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-m", "--checkpoint", required=True)
        sp.add_argument("--device", default="cpu")

    # generate
    p = sub.add_parser("generate", help="sample from a checkpoint")
    _add_checkpoint(p)
    p.add_argument("text", help="description or sequence; '-' for stdin, '@file' for a file")
    p.add_argument(
        "--direction", choices=("auto", "desc2seq", "seq2desc"), default="auto"
    )
    p.add_argument("--modality", default="PROTEIN", help="DNA|RNA|PROTEIN|auto")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--num-samples", type=int, default=1)
    p.add_argument("--unconstrained", action="store_true", help="disable alphabet constraints")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--fasta", action="store_true", help="print sequences as FASTA")
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=_cmd_generate)

    # classify
    p = sub.add_parser("classify", help="zero-shot classification by likelihood ranking")
    _add_checkpoint(p)
    p.add_argument("sequence", help="residue string, or '@file'")
    p.add_argument("candidates", nargs="*", default=[])
    p.add_argument("--candidates-file")
    p.add_argument("--modality", default="auto")
    p.set_defaults(func=_cmd_classify)

    # evaluate
    p = sub.add_parser("evaluate", help="run the evaluation suite")
    _add_checkpoint(p)
    p.add_argument("-d", "--data-dir", required=True)
    p.add_argument("-o", "--out", default="report.json")
    p.add_argument("--split", default="val")
    p.add_argument("--max-perplexity-records", type=int, default=1500)
    p.add_argument("--classification-records", type=int, default=200)
    p.add_argument("--retrieval-pool", type=int, default=48)
    p.add_argument("--retrieval-queries", type=int, default=48)
    p.add_argument("--generation-prompts", type=int, default=32)
    p.add_argument("--generation-tokens", type=int, default=160)
    p.add_argument("--calibration-blocks", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--sections",
        nargs="+",
        default=[
            "baselines",
            "perplexity",
            "classification",
            "retrieval",
            "generation",
            "calibration",
        ],
    )
    p.set_defaults(func=_cmd_evaluate)

    # embed
    p = sub.add_parser("embed", help="extract representations and project them")
    _add_checkpoint(p)
    p.add_argument("-d", "--data-dir", required=True)
    p.add_argument("-o", "--out", default="embeddings.json")
    p.add_argument("--split", default="val")
    p.add_argument("--side", choices=("sequence", "description"), default="sequence")
    p.add_argument("--limit", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_embed)

    # export
    p = sub.add_parser("export", help="export ONNX graphs and the web bundle")
    _add_checkpoint(p)
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--report", help="evaluation JSON to embed in the manifest")
    p.add_argument("--embeddings", help="embedding bundle to copy into the web bundle")
    p.add_argument("--no-cache-graph", action="store_true")
    p.add_argument(
        "--precision",
        choices=("fp32", "int8"),
        default="fp32",
        help="int8 dynamically quantises the cached graph and ships only that "
        "(about seven times smaller, for a browser demo)",
    )
    p.add_argument("--quantise", action="store_true", help="also write int8 weights alongside")
    p.set_defaults(func=_cmd_export)

    # inspect
    p = sub.add_parser("inspect", help="summarise a corpus directory or a checkpoint")
    p.add_argument("target")
    p.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

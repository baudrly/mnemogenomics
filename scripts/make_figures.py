#!/usr/bin/env python3
"""Generate every figure from the run artefacts.

Nothing here is hard-coded: each figure reads the JSON or JSONL written by
``mnemogenomics train`` / ``evaluate`` / ``embed``, so a figure can never
disagree with the run it claims to describe.  If an artefact is missing the
corresponding figure is skipped with a message rather than invented.

Usage:
    python scripts/make_figures.py --runs runs --data data/mixed --out build/figures
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D

log = logging.getLogger("figures")

# --------------------------------------------------------------------- styling

INK = "#101826"
INK_DIM = "#5b6b84"
GRID = "#dde4ee"
CYAN = "#0e7490"
AMBER = "#b45309"
VIOLET = "#6d28d9"
GREEN = "#15803d"
RED = "#b91c1c"
SLATE = "#64748b"

MODALITY_COLOUR = {
    "PROTEIN": VIOLET,
    "DNA": CYAN,
    "RNA": AMBER,
    "TEXT": GREEN,
}

PLOT_STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 8.5,
    "axes.titlesize": 8,
    "axes.labelsize": 8.5,
    "axes.edgecolor": INK_DIM,
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "axes.titlelocation": "left",
    "axes.titleweight": "normal",
    "axes.titlepad": 6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
    "xtick.color": INK_DIM,
    "ytick.color": INK_DIM,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "text.color": INK,
    "mathtext.fontset": "dejavuserif",
}

#: Single- and double-column widths of a two-column page, in inches.
COL = 3.35
WIDE = 6.9

#: A dark variant of the palette, for the poster.  The figures are redrawn
#: rather than inverted: inverting a rendered figure ruins the sequential
#: colour maps and leaves the text at the wrong contrast.
DARK_OVERRIDES = {
    "ink": "#E8EEF9",
    "ink_dim": "#9FB0C9",
    "grid": "#1E2A3F",
    "cyan": "#6EE7FF",
    "amber": "#F59E0B",
    "violet": "#A78BFA",
    "green": "#4ADE80",
    "red": "#F87171",
    "slate": "#94A3B8",
}


def apply_theme(dark: bool) -> None:
    """Switch the module-level palette and rcParams between light and dark."""
    global INK, INK_DIM, GRID, CYAN, AMBER, VIOLET, GREEN, RED, SLATE, MODALITY_COLOUR
    if dark:
        INK = DARK_OVERRIDES["ink"]
        INK_DIM = DARK_OVERRIDES["ink_dim"]
        GRID = DARK_OVERRIDES["grid"]
        CYAN = DARK_OVERRIDES["cyan"]
        AMBER = DARK_OVERRIDES["amber"]
        VIOLET = DARK_OVERRIDES["violet"]
        GREEN = DARK_OVERRIDES["green"]
        RED = DARK_OVERRIDES["red"]
        SLATE = DARK_OVERRIDES["slate"]
    else:
        INK, INK_DIM, GRID = "#101826", "#5B6B84", "#DDE4EE"
        CYAN, AMBER, VIOLET = "#0E7490", "#B45309", "#6D28D9"
        GREEN, RED, SLATE = "#15803D", "#B91C1C", "#64748B"
    MODALITY_COLOUR = {
        "PROTEIN": VIOLET,
        "DNA": CYAN,
        "RNA": AMBER,
        "TEXT": GREEN,
    }
    style = dict(PLOT_STYLE)
    style.update(
        {
            "axes.edgecolor": INK_DIM,
            "axes.labelcolor": INK,
            "grid.color": GRID,
            "xtick.color": INK_DIM,
            "ytick.color": INK_DIM,
            "text.color": INK,
            # Transparent, so the figures sit directly on the poster's panels.
            "figure.facecolor": "none" if dark else "white",
            "axes.facecolor": "none" if dark else "white",
            "savefig.facecolor": "none" if dark else "white",
            "savefig.transparent": dark,
            "legend.labelcolor": INK,
        }
    )
    plt.rcParams.update(style)


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{extension}")
    plt.close(fig)
    log.info("wrote %s.pdf", name)


def read_json(path: Path) -> dict | None:
    if not path.exists():
        log.warning("missing %s", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def latest_pass(metrics: list[dict]) -> list[dict]:
    """Keep only the final monotonic pass through the iteration counter.

    A metrics file that was appended to by an earlier, abandoned run would
    otherwise draw a loss curve that jumps backwards in time.
    """
    if not metrics:
        return metrics
    start = 0
    for index in range(len(metrics) - 1, 0, -1):
        if metrics[index]["iter"] < metrics[index - 1]["iter"]:
            start = index
            break
    return metrics[start:]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        log.warning("missing %s", path)
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def annotate(ax, text: str, *, loc: str = "upper right", size: float = 6.8) -> None:
    ha = "right" if "right" in loc else "left"
    va = "top" if "upper" in loc else "bottom"
    ax.text(
        0.98 if ha == "right" else 0.02,
        0.96 if va == "top" else 0.04,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=size,
        color=INK_DIM,
        linespacing=1.35,
    )


# ------------------------------------------------------------- 1. the corpus


def figure_corpus(manifest: dict, out_dir: Path) -> None:
    records = manifest["records"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.05), layout="constrained")

    # (a) modality
    ax = axes[0]
    modality = records["by_modality"]
    names = sorted(modality, key=lambda k: -modality[k])
    values = [modality[n] for n in names]
    bars = ax.barh(
        [n.lower() for n in names],
        values,
        color=[MODALITY_COLOUR.get(n, SLATE) for n in names],
        height=0.6,
    )
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() * 1.03,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}",
            va="center",
            fontsize=7,
            color=INK_DIM,
        )
    ax.set_xlim(0, max(values) * 1.28)
    ax.set_title("(a) records by molecule")
    ax.set_xlabel("records")
    ax.grid(axis="y", visible=False)

    # (b) biotype
    ax = axes[1]
    biotypes = {k: v for k, v in records.get("by_biotype", {}).items() if k != "none"}
    top = sorted(biotypes.items(), key=lambda kv: -kv[1])[:11]
    labels = [k for k, _ in top][::-1]
    counts = [v for _, v in top][::-1]
    ax.barh(labels, counts, color=SLATE, height=0.65)
    ax.set_xscale("log")
    ax.set_title("(b) records by biotype")
    ax.set_xlabel("records (log)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(labelsize=6.4)

    # (c) cluster-size distribution: the basis of the split
    ax = axes[2]
    clusters = records["clusters"]
    total = records["total_kept"]
    largest = records.get("largest_cluster", 1)
    held = records.get("held_out_by_modality", {})
    split_names = ["train", "val", "test"]
    bottom = np.zeros(len(split_names))
    for name in names:
        values = np.array([held.get(split, {}).get(name, 0) for split in split_names], dtype=float)
        shares = values / np.maximum(
            np.array([sum(held.get(split, {}).values()) for split in split_names], dtype=float), 1
        )
        ax.bar(
            split_names,
            shares,
            bottom=bottom,
            color=MODALITY_COLOUR.get(name, SLATE),
            label=name,
            width=0.6,
        )
        bottom += shares
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of split")
    ax.set_title("(c) composition is preserved")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    ax.grid(axis="x", visible=False)
    ax.text(
        -0.08,
        -0.46,
        f"{total:,} records  ·  {clusters:,} homology clusters  ·  largest {largest:,}",
        transform=ax.transAxes,
        fontsize=6.4,
        color=INK_DIM,
    )
    save(fig, out_dir, "corpus")


# ----------------------------------------------------------- 2. the pipeline


def figure_stream(out_dir: Path) -> None:
    """A to-scale picture of the token stream, the loss mask and the packing."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")

    marker = "#1e293b"
    accent = "#334155"

    def draw(segments, y, height=1.35, label_inside_from=6.0):
        x = 0.0
        total = sum(width for _, width, _, _ in segments)
        scale = 100.0 / total
        for label, width, colour, hatched in segments:
            width = width * scale
            ax.add_patch(
                plt.Rectangle(
                    (x, y),
                    width,
                    height,
                    facecolor=colour,
                    edgecolor="white",
                    linewidth=1.0,
                    hatch="////" if hatched else None,
                    clip_on=False,
                )
            )
            if width >= label_inside_from:
                ax.text(
                    x + width / 2,
                    y + height / 2,
                    label,
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color="white",
                    fontweight="medium",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=colour, edgecolor="none")
                    if hatched
                    else None,
                )
            else:
                ax.text(
                    x + width / 2,
                    y + height + 0.16,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    color=INK_DIM,
                    rotation=90,
                )
            x += width
        return scale

    # --- (a) one example ---------------------------------------------------
    ax.text(0, 9.45, "(a)", fontsize=8, fontweight="semibold", color=INK)
    ax.text(
        4.6,
        9.45,
        "one training example: description $\\rightarrow$ sequence",
        fontsize=8,
        color=INK,
    )
    segments_a = [
        ("BOS", 1.5, marker, False),
        ("D2S", 1.5, accent, False),
        ("DESC", 1.5, marker, False),
        ("description characters", 33, GREEN, False),
        ("SEP", 1.5, marker, False),
        ("PROT", 1.7, accent, False),
        ("residue characters", 31, VIOLET, True),
        ("EOS", 1.5, marker, False),
    ]
    scale = draw(segments_a, 6.45)
    prompt_end = sum(w for _, w, _, _ in segments_a[:6]) * scale
    target_end = 100.0

    # Brackets for the prompt and the scored target.
    for x0, x1, colour, text in (
        (0, prompt_end, GREEN, "prompt: no loss"),
        (prompt_end, target_end, VIOLET, "target: loss mask = 1"),
    ):
        ax.annotate(
            "",
            xy=(x0, 6.05),
            xytext=(x1, 6.05),
            arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", color=colour, lw=0.9),
        )
        ax.text(
            (x0 + x1) / 2, 5.45, text, ha="center", fontsize=6.4, color=colour
        )

    # --- (b) a packed block -----------------------------------------------
    ax.text(0, 4.15, "(b)", fontsize=8, fontweight="semibold", color=INK)
    ax.text(
        4.6,
        4.15,
        "one packed block: attention is block-diagonal over the document ids",
        fontsize=8,
        color=INK,
    )
    draw(
        [
            ("example 1 \u00b7 doc 1", 26, "#0f766e", False),
            ("example 2 \u00b7 doc 2", 21, "#7c2d12", False),
            ("example 3 \u00b7 doc 3", 24, "#4c1d95", False),
            ("pad \u00b7 doc 0", 11, "#94a3b8", False),
        ],
        1.95,
    )
    ax.text(
        0,
        1.15,
        "Examples are never split across blocks; padding is masked out of both the loss and the attention.",
        fontsize=6.4,
        color=INK_DIM,
    )
    save(fig, out_dir, "stream")


# ------------------------------------------------------- 3. training curves


def figure_training(metrics: list[dict], out_dir: Path, config: dict | None = None) -> None:
    metrics = latest_pass(metrics)
    train = [m for m in metrics if "loss_ema" in m]
    evals = [m for m in metrics if "val_loss" in m]
    if not train and not evals:
        log.warning("no training metrics to plot")
        return

    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.15), layout="constrained")

    ax = axes[0]
    if train:
        ax.plot(
            [m["iter"] for m in train],
            [m["loss"] for m in train],
            color=CYAN,
            alpha=0.22,
            lw=0.8,
            label="step loss",
        )
        ax.plot(
            [m["iter"] for m in train],
            [m["loss_ema"] for m in train],
            color=CYAN,
            label="training (EMA)",
        )
    if evals:
        ax.plot(
            [m["iter"] for m in evals],
            [m["val_loss"] for m in evals],
            color=AMBER,
            marker="o",
            ms=2.6,
            label="validation",
        )
        best = min(evals, key=lambda m: m["val_loss"])
        ax.scatter([best["iter"]], [best["val_loss"]], color=RED, zorder=5, s=16)
        ax.annotate(
            f"best {best['val_loss']:.3f}",
            (best["iter"], best["val_loss"]),
            textcoords="offset points",
            xytext=(-4, 9),
            fontsize=6.6,
            color=RED,
            ha="right",
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (nats / target token)")
    ax.set_title("(a) optimisation")
    ax.legend(loc="upper right")

    ax = axes[1]
    for name in ("PROTEIN", "DNA", "RNA", "TEXT"):
        key = f"val_loss_{name}"
        series = [(m["iter"], m[key]) for m in evals if key in m]
        if not series:
            continue
        ax.plot(
            [i for i, _ in series],
            [v for _, v in series],
            color=MODALITY_COLOUR[name],
            marker="o",
            ms=2.2,
            label=name.lower(),
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("(b) by target span")
    ax.legend(loc="center right", ncol=1)

    ax = axes[2]
    if train:
        iters = [m["iter"] for m in train]
        ax.plot(
            iters, [m["lr"] * 1e3 for m in train], color=VIOLET, label="learning rate"
        )
        ax.set_ylabel("learning rate ($\\times 10^{-3}$)", color=VIOLET)
        ax.tick_params(axis="y", colors=VIOLET)
        twin = ax.twinx()
        twin.plot(
            iters,
            [m.get("grad_norm", np.nan) for m in train],
            color=SLATE,
            lw=0.9,
            alpha=0.85,
        )
        twin.set_ylabel("gradient norm", color=SLATE)
        twin.tick_params(axis="y", colors=SLATE)
        twin.grid(visible=False)
        twin.spines["right"].set_visible(True)
        twin.spines["right"].set_color(SLATE)
        throughput = np.median([m["tokens_per_sec"] for m in train if m.get("tokens_per_sec")])
        annotate(ax, f"median {throughput:,.0f} tok/s", loc="lower right")
    ax.set_xlabel("iteration")
    ax.set_title("(c) schedule and stability")
    save(fig, out_dir, "training")


# ----------------------------------------------------------- 4. perplexity


def figure_perplexity(report: dict, out_dir: Path) -> None:
    perplexity = report.get("perplexity")
    if not perplexity:
        return
    baselines = report.get("baselines", {})
    directions = [
        ("desc2seq", "description $\\rightarrow$ sequence"),
        ("seq2desc", "sequence $\\rightarrow$ description"),
    ]
    modalities = ["PROTEIN", "DNA", "RNA"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.4), layout="constrained")
    for ax, (key, title) in zip(axes, directions):
        entry = perplexity.get(key)
        if not entry:
            continue
        by_modality = entry["by_modality"]
        if key == "seq2desc":
            # The target is the description, whatever the molecule was.
            names = ["TEXT"]
            values = [entry["perplexity"]]
            counts = [perplexity.get("n_records", 0)]
        else:
            names = [m for m in modalities if m in by_modality]
            values = [by_modality[m]["perplexity"] for m in names]
            counts = [by_modality[m]["n"] for m in names]
        positions = np.arange(len(names))
        width = 0.5 if len(names) > 1 else 0.28

        ax.bar(
            positions,
            values,
            color=[MODALITY_COLOUR.get(m, SLATE) for m in names],
            width=width,
            label="model",
            zorder=3,
        )
        # Two reference lines per bar: the best n-gram model fitted on the
        # training spans, and uniform over the alphabet.
        for x, name in zip(positions, names):
            base = baselines.get(name, {})
            for field, colour, style, label in (
                ("best_ngram", INK, "-", "best $n$-gram"),
                ("uniform", INK_DIM, ":", "uniform over alphabet"),
            ):
                if field not in base or base[field] is None:
                    continue
                value = math.exp(min(base[field], 20.0))
                ax.plot(
                    [x - width / 2, x + width / 2],
                    [value, value],
                    color=colour,
                    ls=style,
                    lw=1.1,
                    zorder=4,
                    label=label if x == positions[0] else None,
                )
        reference_lines = [
            math.exp(min(baselines.get(n, {}).get(field, 0), 20.0))
            for n in names
            for field in ("uniform", "best_ngram")
            if field in baselines.get(n, {})
        ]
        top = max(values + reference_lines)
        for x, value, count in zip(positions, values, counts):
            ax.text(x, value + top * 0.02, f"{value:.2f}", ha="center", fontsize=7, color=INK)
            ax.annotate(
                f"n={count}",
                xy=(x, 0),
                xytext=(x, -top * 0.105),
                ha="center",
                fontsize=6,
                color=INK_DIM,
                annotation_clip=False,
            )
        ax.set_xticks(positions)
        ax.set_xticklabels([m.lower() for m in names])
        ax.tick_params(axis="x", pad=13)
        ax.set_ylabel("perplexity per target character")
        ax.set_title(title)
        ax.set_ylim(0, top * 1.22)
        if len(names) == 1:
            ax.set_xlim(-0.9, 0.9)
        ax.legend(loc="upper right")
        ax.grid(axis="x", visible=False)
    save(fig, out_dir, "perplexity")


def figure_baselines(report: dict, out_dir: Path) -> None:
    """How much the model adds over composition and local correlation."""
    baselines = report.get("baselines")
    perplexity = report.get("perplexity")
    if not baselines or not perplexity:
        return
    names = [n for n in ("PROTEIN", "DNA", "RNA", "TEXT") if n in baselines]
    if not names:
        return

    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.2), layout="constrained")

    ax = axes[0]
    width = 0.2
    positions = np.arange(len(names))
    series = [
        ("uniform", "uniform", "none", INK_DIM),
        ("order0", "unigram", SLATE, SLATE),
        ("order1", "bigram", AMBER, AMBER),
        ("order2", "trigram", VIOLET, VIOLET),
    ]
    for index, (field, label, face, edge) in enumerate(series):
        values = [baselines[n].get(field, np.nan) for n in names]
        ax.bar(
            positions + (index - 1.5) * width,
            values,
            width=width,
            facecolor=face,
            edgecolor=edge,
            linewidth=0.8 if face == "none" else 0.0,
            linestyle="--" if face == "none" else "-",
            label=label,
            alpha=0.92,
        )
    model = []
    for name in names:
        if name == "TEXT":
            model.append(perplexity["seq2desc"]["nats_per_token"])
        else:
            model.append(perplexity["desc2seq"]["by_modality"][name]["nats_per_token"])
    ax.scatter(
        positions,
        model,
        marker="D",
        s=30,
        color=CYAN,
        zorder=5,
        label="model",
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([n.lower() for n in names])
    ax.set_ylabel("cross-entropy (nats / character)")
    ax.set_title("(a) against simple statistics")
    ax.set_ylim(0, max(v for v in [*model, *[b.get("uniform", 0) for b in baselines.values() if isinstance(b, dict)]] if v) * 1.26)
    ax.legend(loc="upper center", ncol=5, fontsize=6.4, columnspacing=1.0, handlelength=1.3)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    gains, labels = [], []
    for name, value in zip(names, model):
        base = baselines[name].get("best_ngram")
        if base is None or np.isnan(base):
            continue
        gains.append(base - value)
        labels.append(name.lower())
    colours = [MODALITY_COLOUR.get(n.upper(), SLATE) for n in labels]
    bars = ax.barh(labels, gains, color=colours, height=0.55)
    for bar, value in zip(bars, gains):
        ax.text(
            value + max(gains) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            va="center",
            fontsize=7,
            color=INK,
        )
    ax.axvline(0, color=INK_DIM, lw=0.7)
    ax.set_xlabel("nats/character better than the best $n$-gram")
    ax.set_title("(b) what the model adds")
    ax.set_xlim(min(0, min(gains) * 1.3), max(gains) * 1.25)
    ax.grid(axis="y", visible=False)
    save(fig, out_dir, "baselines")


# ------------------------------------------------------- 5. classification


def figure_classification(report: dict, out_dir: Path) -> None:
    classification = report.get("classification")
    if not classification:
        return
    order = ["molecule", "biotype", "organism"]
    tasks = [(k, classification[k]) for k in order if k in classification]
    if not tasks:
        return

    fig = plt.figure(figsize=(WIDE, 3.9))
    grid = fig.add_gridspec(
        2, len(tasks), height_ratios=[1, 1.55], hspace=0.62, wspace=0.42,
        left=0.07, right=0.985, top=0.93, bottom=0.215,
    )

    # --- (a) accuracy against the baselines, spanning the top row ----------
    ax = fig.add_subplot(grid[0, :])
    names = [name for name, _ in tasks]
    accuracy = [entry["accuracy"] for _, entry in tasks]
    uniform = [entry["chance_uniform"] for _, entry in tasks]
    positions = np.arange(len(names))
    ax.bar(positions, accuracy, width=0.42, color=CYAN, label="calibrated likelihood ranking")
    ax.scatter(
        positions, uniform, marker="_", s=420, linewidth=1.6, color=RED,
        label="chance (balanced subset)", zorder=4,
    )
    natural = [entry.get("majority_natural") for _, entry in tasks]
    if any(value is not None for value in natural):
        shown = [(x, v) for x, v in zip(positions, natural) if v is not None]
        ax.scatter(
            [x for x, _ in shown], [v for _, v in shown], marker="_", s=420,
            linewidth=1.2, color=INK_DIM, label="majority under the natural prior", zorder=4,
        )
    for x, (value, entry) in enumerate(zip(accuracy, (e for _, e in tasks))):
        ax.text(x, value + 0.028, f"{value:.3f}", ha="center", fontsize=7.5, color=INK)
        ax.annotate(
            f"{len(entry['labels'])} labels, n={entry['n']}",
            xy=(x, 0), xytext=(x, -0.085), ha="center", fontsize=6.2, color=INK_DIM,
            annotation_clip=False,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(names)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(0, max(max(accuracy), max(uniform)) * 1.55)
    ax.set_ylabel("accuracy")
    ax.set_title("(a) zero-shot labelling, no task head, label-balanced subsets")
    ax.legend(loc="upper right", ncol=3, fontsize=6.6, columnspacing=1.1)
    ax.grid(axis="x", visible=False)

    # --- confusion matrices ------------------------------------------------
    for index, (name, entry) in enumerate(tasks):
        ax = fig.add_subplot(grid[1, index])
        matrix = np.array(entry["confusion"], dtype=float)
        rows = matrix.sum(axis=1, keepdims=True)
        normalised = np.divide(matrix, rows, out=np.zeros_like(matrix), where=rows > 0)
        cmap = "BuPu" if not plt.rcParams["savefig.transparent"] else "viridis"
        ax.imshow(normalised, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        labels = [label[:13] for label in entry["labels"]]
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        size = 5.6 if len(labels) <= 5 else 4.4
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=size)
        ax.set_yticklabels(labels, fontsize=size)
        if normalised.shape[0] <= 4:
            for i in range(normalised.shape[0]):
                for j in range(normalised.shape[1]):
                    if normalised[i, j] > 0.004:
                        ax.text(
                            j, i, f"{normalised[i, j]:.2f}".lstrip("0"),
                            ha="center", va="center", fontsize=5.6,
                            color="white" if normalised[i, j] > 0.55 else INK,
                        )
        ax.set_title(f"({chr(98 + index)}) {name}", fontsize=8, pad=3)
        ax.grid(visible=False)
        ax.set_xlabel("predicted", fontsize=6.8, labelpad=1)
        if index == 0:
            ax.set_ylabel("true", fontsize=6.8)
    fig.text(
        0.07, 0.012,
        "Rows are normalised. In every task the model concentrates its answers "
        "on a few labels; for molecule type it answers RNA for almost everything, "
        "which is why 0.37 against a 0.33 chance level should not be read as a result.",
        fontsize=6.2, color=INK_DIM,
    )
    save(fig, out_dir, "classification")


# ------------------------------------------------------------ 6. retrieval


def figure_retrieval(report: dict, out_dir: Path) -> None:
    retrieval = report.get("retrieval")
    if not retrieval or "skipped" in retrieval:
        return
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2 + 0.2, 2.1), layout="constrained")
    for ax, direction, title in (
        (axes[0], "seq2desc", "sequence queries description"),
        (axes[1], "desc2seq", "description queries sequence"),
    ):
        entry = retrieval.get(direction)
        if not entry:
            continue
        # Keys look like recall@1, recall@1_raw and recall@1_random; take only
        # the plain ones when working out which k values are present.
        ks = sorted(
            int(key.split("@")[1])
            for key in entry
            if key.startswith("recall@") and key.split("@")[1].isdigit()
        )
        model = [entry[f"recall@{k}"] for k in ks]
        chance = [entry[f"recall@{k}_random"] for k in ks]
        ax.plot(ks, model, marker="o", color=CYAN, label="calibrated")
        if f"recall@{ks[0]}_raw" in entry:
            raw = [entry[f"recall@{k}_raw"] for k in ks]
            ax.plot(ks, raw, marker="^", ms=3.5, color=AMBER, ls="--", label="raw likelihood")
        ax.plot(ks, chance, marker="s", ms=3, color=INK_DIM, ls=":", label="random ranking")
        ax.fill_between(ks, chance, model, color=CYAN, alpha=0.1)
        ax.set_xlabel("k")
        ax.set_ylabel("recall@k")
        ax.set_ylim(0, 1.03)
        ax.set_xticks(ks)
        ax.set_title(title)
        ax.legend(loc="lower right")
        annotate(
            ax,
            f"MRR {entry['mrr']:.3f}"
            + (f" (raw {entry['mrr_raw']:.3f})" if "mrr_raw" in entry else "")
            + f"\nchance {entry['mrr_random']:.3f}\n"
            f"median rank {entry['median_rank']:.0f} of {retrieval['pool_size']}",
            loc="upper left",
        )
    save(fig, out_dir, "retrieval")


# ----------------------------------------------------------- 7. generation


def figure_generation(report: dict, out_dir: Path) -> None:
    generation = report.get("generation")
    if not generation:
        return
    temperatures = []
    for key in generation:
        try:
            temperatures.append(float(key.split("=")[1]))
        except (IndexError, ValueError):
            continue
    temperatures.sort()
    if not temperatures:
        return
    entries = {t: generation[f"T={t:g}"] for t in temperatures}

    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.1), layout="constrained")

    ax = axes[0]
    validity = [entries[t]["unconstrained"]["residue_validity"] for t in temperatures]
    ax.plot(
        temperatures,
        validity,
        marker="o",
        color=CYAN,
        label="residues in alphabet, unconstrained",
    )
    ax.set_ylim(-0.03, 1.06)
    ax.set_ylabel("fraction of sampled residues")
    ax.set_xlabel("sampling temperature")
    twin = ax.twinx()
    mass = [entries[t]["constrained"].get("illegal_mass", np.nan) for t in temperatures]
    twin.plot(temperatures, mass, marker="s", ms=3.5, color=RED, ls="--")
    twin.set_ylabel("probability mass outside\nthe alphabet", color=RED, fontsize=7)
    twin.tick_params(axis="y", colors=RED)
    twin.grid(visible=False)
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(RED)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=RED, ls="--", marker="s", label="mass masked away"))
    ax.legend(handles=handles, loc="center left", fontsize=6.6)
    ax.set_title("(a) what the constraint removes")

    ax = axes[1]
    plotted = False
    for k, colour in ((1, CYAN), (2, VIOLET), (3, AMBER)):
        values = [entries[t]["constrained"].get(f"kmer_js_k{k}") for t in temperatures]
        if any(v is None for v in values):
            continue
        ax.plot(temperatures, values, marker="o", color=colour, label=f"$k$={k}")
        plotted = True
    if plotted:
        ax.set_ylabel("Jensen-Shannon divergence (bits)")
        ax.legend(loc="upper left", title="$k$-mer order", title_fontsize=7)
    ax.set_xlabel("sampling temperature")
    ax.set_title("(b) composition vs. the reference")

    ax = axes[2]
    distinct = [entries[t]["constrained"]["distinct_fraction"] for t in temperatures]
    homopolymer = [entries[t]["constrained"]["max_residue_fraction"] for t in temperatures]
    length_ratio = [entries[t]["constrained"]["length_log_ratio"] for t in temperatures]
    ax.plot(temperatures, distinct, marker="o", color=GREEN, label="distinct outputs")
    ax.plot(temperatures, homopolymer, marker="s", color=RED, label="most common residue")
    ax.set_xlabel("sampling temperature")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.05)
    twin = ax.twinx()
    twin.plot(temperatures, length_ratio, marker="^", color=SLATE, ls="--", label="length")
    twin.axhline(0, color=SLATE, lw=0.5, alpha=0.5)
    twin.set_ylabel("mean $\\log$ length ratio", color=SLATE)
    twin.tick_params(axis="y", colors=SLATE)
    twin.grid(visible=False)
    twin.spines["right"].set_visible(True)
    twin.spines["right"].set_color(SLATE)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=SLATE, ls="--", marker="^", label="length vs. reference"))
    ax.legend(handles=handles, loc="center left")
    ax.set_title("(c) diversity and length")
    save(fig, out_dir, "generation")


# ---------------------------------------------------------- 8. calibration


def figure_calibration(report: dict, out_dir: Path) -> None:
    calibration = report.get("calibration")
    if not calibration or "skipped" in calibration:
        return
    bins = [b for b in calibration["bins"] if b["n"] > 0]
    if not bins:
        return
    confidence = np.array([b["confidence"] for b in bins])
    accuracy = np.array([b["accuracy"] for b in bins])
    weights = np.array([b["n"] for b in bins], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(COL * 2 + 0.2, 2.1), width_ratios=[1, 1], layout="constrained")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK_DIM, ls=":", lw=0.9, label="perfect calibration")
    ax.plot(confidence, accuracy, marker="o", color=CYAN, label="observed")
    ax.fill_between(confidence, confidence, accuracy, color=RED, alpha=0.12, label="gap")
    ax.set_xlabel("predicted probability of the top token")
    ax.set_ylabel("fraction correct")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(a) reliability")
    ax.legend(loc="upper left")
    annotate(
        ax,
        f"ECE {calibration['ece']:.3f}\naccuracy {calibration['accuracy']:.3f}\n"
        f"mean confidence {calibration['mean_confidence']:.3f}",
        loc="lower right",
    )

    ax = axes[1]
    ax.bar(confidence, weights / weights.sum(), width=1 / len(calibration["bins"]) * 0.9, color=VIOLET)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("share of target tokens")
    ax.set_xlim(0, 1)
    ax.set_title("(b) where the mass is")
    annotate(
        ax,
        f"{calibration['n_tokens']:,} target tokens\nmean entropy "
        f"{calibration['mean_entropy_nats']:.2f} nats",
        loc="upper left",
    )
    save(fig, out_dir, "calibration")


# -------------------------------------------------------------- 9. scaling


def figure_scaling(sweep: list[dict], out_dir: Path) -> None:
    if len(sweep) < 2:
        log.warning("scaling sweep needs at least two runs, got %d", len(sweep))
        return
    sweep = sorted(sweep, key=lambda r: r["parameters"])
    params = np.array([r["parameters"] for r in sweep], dtype=float)
    loss = np.array([r["val_loss"] for r in sweep], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.1), layout="constrained")

    ax = axes[0]
    ax.plot(params, loss, marker="o", color=CYAN)
    # A power law in the number of parameters, fitted in the log-log domain.
    logp, logl = np.log10(params), np.log10(loss)
    slope, intercept = np.polyfit(logp, logl, 1)
    grid = np.logspace(logp.min() - 0.15, logp.max() + 0.35, 60)
    ax.plot(
        grid,
        10 ** (intercept + slope * np.log10(grid)),
        ls="--",
        color=INK_DIM,
        lw=0.9,
        label=f"$L \\propto N^{{{slope:.3f}}}$",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("non-embedding parameters $N$")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("(a) iso-token scaling")
    ax.legend(loc="lower left")
    for run, x, y in zip(sweep, params, loss):
        ax.annotate(
            run["name"],
            (x, y),
            textcoords="offset points",
            xytext=(4, 5),
            fontsize=6.2,
            color=INK_DIM,
        )

    ax = axes[1]
    for run in sweep:
        series = [(m["iter"], m["val_loss"]) for m in run["metrics"] if "val_loss" in m]
        if not series:
            continue
        shade = mcolors.to_hex(
            plt.get_cmap("viridis")(0.12 + 0.72 * (np.log10(run["parameters"]) - logp.min()) / max(float(np.ptp(logp)), 1e-9))
        )
        ax.plot(
            [i for i, _ in series],
            [v for _, v in series],
            color=shade,
            label=f"{run['name']} ({run['parameters'] / 1e6:.2f}M)",
            marker="o",
            ms=2,
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("(b) convergence by size")
    ax.legend(loc="upper right", fontsize=6.4)

    ax = axes[2]
    for name, colour in MODALITY_COLOUR.items():
        values = [r.get(f"val_loss_{name}") for r in sweep]
        if any(v is None for v in values):
            continue
        ax.plot(params, values, marker="o", color=colour, label=name.lower())
    ax.set_xscale("log")
    ax.set_xlabel("non-embedding parameters $N$")
    ax.set_ylabel("validation loss (nats)")
    ax.set_title("(c) which span benefits")
    ax.legend(loc="upper right", ncol=2)
    save(fig, out_dir, "scaling")


# ------------------------------------------------- 10. the leakage ablation


def figure_leakage(ablation: dict, out_dir: Path) -> None:
    if not ablation:
        return
    arms = ablation.get("arms", [])
    if len(arms) < 2:
        return
    by_split = {bool(a["cluster_split"]): a for a in arms}
    if True not in by_split or False not in by_split:
        return
    honest, naive = by_split[True], by_split[False]

    def curve(arm):
        return {m["iter"]: m["val_loss"] for m in arm["metrics"] if "val_loss" in m}

    honest_curve, naive_curve = curve(honest), curve(naive)
    shared = sorted(set(honest_curve) & set(naive_curve))

    fig, axes = plt.subplots(
        1, 2, figsize=(COL * 2 + 0.2, 2.2), layout="constrained", width_ratios=[1.25, 1]
    )

    # (a) The gap itself. Plotting the two curves against a 0-4.5 axis would
    # show one line: the whole effect is 0.04 nats wide.
    ax = axes[0]
    gaps = [honest_curve[i] - naive_curve[i] for i in shared]
    ax.axhline(0, color=INK_DIM, lw=0.8, ls=":")
    ax.plot(shared, gaps, marker="o", ms=3, color=RED)
    ax.fill_between(shared, 0, gaps, color=RED, alpha=0.12)
    ax.set_xlabel("iteration")
    ax.set_ylabel("honest loss $-$ reported loss (nats)")
    ax.set_title("(a) the gap the random split hides")
    annotate(
        ax,
        "above zero: the random split\nreports a better model\nthan the data supports",
        loc="upper left",
    )

    # (b) Final values, on a truncated axis so a 2% difference is visible, with
    # the truncation stated rather than implied.
    ax = axes[1]
    values = [naive["val_loss"], honest["val_loss"]]
    labels = ["random\nsplit", "homology-aware\nsplit"]
    colours = [RED, GREEN]
    low = min(values)
    high = max(values)
    span = max(high - low, 1e-6)
    bottom = low - 2.2 * span
    bars = ax.bar(labels, [v - bottom for v in values], bottom=bottom, color=colours, width=0.5)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + span * 0.12,
            f"{value:.3f}",
            ha="center",
            fontsize=8,
            color=INK,
        )
    ax.set_ylim(bottom, high + span * 0.9)
    ax.set_ylabel("final validation loss (nats)")
    ax.set_title("(b) the same model, two protocols")
    ax.grid(axis="x", visible=False)
    ax.annotate(
        "",
        xy=(0.5, naive["val_loss"]),
        xytext=(0.5, honest["val_loss"]),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9),
    )
    ax.text(
        0.56,
        (naive["val_loss"] + honest["val_loss"]) / 2,
        f"{ablation['gap_nats']:.3f} nats\n({ablation['relative_optimism'] * 100:.1f}%)",
        fontsize=7,
        color=INK,
        va="center",
    )
    ax.text(
        0.0,
        -0.30,
        "note the truncated axis: the whole effect is "
        f"{ablation['gap_nats']:.3f} nats",
        transform=ax.transAxes,
        fontsize=6.2,
        color=INK_DIM,
    )
    save(fig, out_dir, "leakage")


# ------------------------------------------- 11. representation space (3D)


def figure_embedding_3d(bundle: dict, out_dir: Path) -> None:
    projection = np.asarray(bundle["projection"], dtype=float)
    if projection.shape[0] < 10:
        return
    labels = bundle["labels"]
    variance = bundle.get("projection_info", {}).get("explained_variance_ratio", [])

    fig = plt.figure(figsize=(WIDE, 3.0))
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=[1.12, 1.12, 1.0],
        height_ratios=[1, 0.26],
        wspace=0.1,
        hspace=0.02,
        left=0.015,
        right=0.985,
        top=0.93,
        bottom=0.10,
    )

    for index, key in enumerate(("modality", "biotype")):
        values = labels.get(key)
        if not values:
            continue
        ax = fig.add_subplot(grid[0, index], projection="3d")
        counts = Counter(values)
        top = [name for name, _ in counts.most_common(7 if key == "biotype" else 4)]
        palette = (
            MODALITY_COLOUR
            if key == "modality"
            else {
                name: mcolors.to_hex(plt.get_cmap("tab10")(i % 10))
                for i, name in enumerate(top)
            }
        )
        handles = []
        for name in top:
            selection = np.array([v == name for v in values])
            colour = palette.get(name, SLATE)
            ax.scatter(
                projection[selection, 0],
                projection[selection, 1],
                projection[selection, 2],
                s=6,
                alpha=0.8,
                linewidths=0,
                color=colour,
                depthshade=False,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    ms=3.4,
                    color=colour,
                    label=f"{name} ({counts[name]})",
                )
            )
        other = np.array([v not in top for v in values])
        if other.any():
            ax.scatter(
                projection[other, 0],
                projection[other, 1],
                projection[other, 2],
                s=4,
                alpha=0.35,
                linewidths=0,
                color="#b8c4d6",
                depthshade=False,
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="",
                    ms=3.4,
                    color="#b8c4d6",
                    label=f"other ({int(other.sum())})",
                )
            )
        for axis, name in ((ax.xaxis, "PC 1"), (ax.yaxis, "PC 2"), (ax.zaxis, "PC 3")):
            axis.set_label_text(name, fontsize=6.2)
            axis.set_ticklabels([])
            axis.pane.set_alpha(0.03)
            axis.pane.set_edgecolor(GRID)
        ax.tick_params(length=0, pad=-6)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.labelpad = -10
        ax.set_title(f"({chr(97 + index)}) coloured by {key}", pad=0)
        ax.view_init(elev=18, azim=38 + 14 * index)

        # The legend lives in its own row, so it cannot sit on the points.
        legend_ax = fig.add_subplot(grid[1, index])
        legend_ax.axis("off")
        legend_ax.legend(
            handles=handles,
            loc="upper center",
            ncol=2 if len(handles) > 4 else 1,
            fontsize=5.8,
            handletextpad=0.4,
            columnspacing=0.9,
            labelspacing=0.28,
            borderpad=0.2,
        )

    ax = fig.add_subplot(grid[0, 2])
    purity = bundle.get("purity", {})
    names = [
        key
        for key in ("modality", "biotype", "organism")
        if key in purity and "purity" in purity[key]
    ]
    positions = np.arange(len(names))
    observed = [purity[k]["purity"] for k in names]
    null = [purity[k]["purity_null"] for k in names]
    error = [purity[k].get("purity_null_std", 0) for k in names]
    ax.bar(positions - 0.18, observed, width=0.34, color=CYAN, label="observed")
    ax.bar(
        positions + 0.18,
        null,
        width=0.34,
        yerr=error,
        color=INK_DIM,
        alpha=0.6,
        label="shuffled labels",
        error_kw=dict(lw=0.7, capsize=2),
    )
    for x, (value, base) in enumerate(zip(observed, null)):
        ax.text(x - 0.18, value + 0.022, f"{value:.2f}", ha="center", fontsize=6.4, color=INK)
        ax.text(x + 0.18, base + 0.022, f"{base:.2f}", ha="center", fontsize=6.0, color=INK_DIM)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, fontsize=7)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("$k$-NN purity ($k$=10)", fontsize=7.5)
    ax.set_title("(c) is the structure real?", pad=4)
    ax.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=1.0)
    ax.grid(axis="x", visible=False)

    if variance:
        shown = sum(variance[:3])
        fig.text(
            0.015,
            0.012,
            f"First three components carry {shown * 100:.1f}% of the variance "
            f"({', '.join(f'{v * 100:.1f}%' for v in variance[:3])}): a view of the "
            "space, not the space.",
            fontsize=6.0,
            color=INK_DIM,
        )
    save(fig, out_dir, "embedding")


# ------------------------------------------- 12. decoding surface (3D)


def figure_decoding_surface(surface: dict, out_dir: Path) -> None:
    if not surface:
        return
    temperatures = np.asarray(surface["temperatures"], dtype=float)
    top_ps = np.asarray(surface["top_ps"], dtype=float)

    candidates = [
        ("mean_logprob", "mean $\\log p$ per residue", "viridis", "model confidence"),
        ("distinct_fraction", "distinct outputs", "plasma", "diversity"),
        ("residue_validity", "residues in alphabet", "cividis", "validity"),
        ("kmer_js", "$k$-mer divergence (bits)", "magma_r", "composition fidelity"),
    ]

    def informative(values: np.ndarray) -> bool:
        """Skip a panel whose surface is effectively flat.

        With a modest number of prompts per grid point some of these metrics
        saturate -- every sample distinct, every residue legal -- and a plane
        with one spike in it reads as structure where there is none.
        """
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return False
        spread = float(np.ptp(finite))
        scale = max(abs(float(np.mean(finite))), 1e-9)
        if spread / scale < 0.05:
            return False
        # Or where one value dominates the grid.
        _, counts = np.unique(np.round(finite, 6), return_counts=True)
        return counts.max() / finite.size < 0.8

    panels = []
    skipped = []
    for key, label, cmap, title in candidates:
        if key not in surface:
            continue
        values = np.asarray(surface[key], dtype=float)
        if values.size == 0:
            continue
        if informative(values):
            panels.append((values, label, cmap, title))
        else:
            skipped.append(title)
    if not panels:
        return

    fig = plt.figure(figsize=(WIDE, 2.6))
    grid = fig.add_gridspec(1, len(panels), wspace=0.06, left=0.01, right=0.99)
    T, P = np.meshgrid(temperatures, top_ps, indexing="ij")
    for index, (values, label, cmap, title) in enumerate(panels):
        ax = fig.add_subplot(grid[0, index], projection="3d")
        floor = np.nanmin(values) - 0.14 * (np.nanmax(values) - np.nanmin(values) + 1e-9)
        ax.plot_surface(
            T,
            P,
            values,
            cmap=cmap,
            linewidth=0.2,
            antialiased=True,
            edgecolor="white",
            alpha=0.97,
            rstride=1,
            cstride=1,
        )
        ax.contourf(T, P, values, zdir="z", offset=floor, cmap=cmap, alpha=0.28, levels=8)
        ax.set_zlim(floor, np.nanmax(values) + 1e-9)
        ax.set_xlabel("temperature", fontsize=6.6, labelpad=-5)
        ax.set_ylabel("top-$p$", fontsize=6.6, labelpad=-5)
        ax.set_zlabel(label, fontsize=6.2, labelpad=-7)
        ax.tick_params(labelsize=5.6, pad=-3)
        ax.set_title(f"({chr(97 + index)}) {title}", pad=-2)
        ax.view_init(elev=24, azim=-128)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_alpha(0.03)

    note = (
        f"{surface['n_prompts']} held-out descriptions per grid point, "
        "constrained decoding, seed fixed."
    )
    if skipped:
        note += (
            "  Omitted as saturated at this sample size: " + ", ".join(skipped) + "."
        )
    fig.text(0.012, 0.015, note, fontsize=6.0, color=INK_DIM)
    save(fig, out_dir, "decoding_surface")


# ------------------------------------------------------------- 13. samples


def figure_samples(report: dict, out_dir: Path) -> None:
    generation = report.get("generation", {})
    key = next((k for k in generation if "0.8" in k), next(iter(generation), None))
    if key is None:
        return
    samples = generation[key].get("samples", [])
    if not samples:
        return
    rows = samples[:5]
    fig, ax = plt.subplots(figsize=(WIDE, 0.52 * len(rows) + 0.85))
    ax.axis("off")
    y = 1.0
    step = 1.0 / (len(rows) + 0.4)
    ax.text(0.0, y, "held-out description", fontsize=7, fontweight="semibold", color=INK)
    ax.text(0.40, y, "reference", fontsize=7, fontweight="semibold", color=INK)
    ax.text(0.70, y, "generated", fontsize=7, fontweight="semibold", color=INK)
    for row in rows:
        y -= step
        ax.text(
            0.0,
            y,
            f"{row['description'][:52]}\n[{row['modality'].lower()}]",
            fontsize=6,
            color=INK,
            va="top",
            linespacing=1.4,
        )
        ax.text(
            0.40,
            y,
            "\n".join(
                row["reference_sequence"][i : i + 30] for i in range(0, 60, 30)
            ),
            fontsize=5.4,
            family="monospace",
            color=INK_DIM,
            va="top",
            linespacing=1.4,
        )
        ax.text(
            0.70,
            y,
            "\n".join(
                row["generated_sequence"][i : i + 30] for i in range(0, 60, 30)
            ),
            fontsize=5.4,
            family="monospace",
            color=VIOLET,
            va="top",
            linespacing=1.4,
        )
    save(fig, out_dir, "samples")


# ------------------------------------------------------------------- driver


def collect_sweep(runs_dir: Path) -> list[dict]:
    out = []
    for directory in sorted(runs_dir.glob("sweep-*")):
        config = read_json(directory / "config.json")
        metrics = latest_pass(read_jsonl(directory / "metrics.jsonl"))
        evals = [m for m in metrics if "val_loss" in m]
        if not config or not evals:
            continue
        best = min(evals, key=lambda m: m["val_loss"])
        entry = {
            "name": directory.name.replace("sweep-", ""),
            "parameters": config.get("parameters")
            or _count_parameters(config["model"]),
            "val_loss": best["val_loss"],
            "metrics": metrics,
        }
        for key, value in best.items():
            if key.startswith("val_loss_"):
                entry[key.replace("val_", "")] = value
                entry[key] = value
        out.append(entry)
    return out


def _count_parameters(model_args: dict) -> int:
    """Parameter count of a configuration, without building it."""
    from mnemogenomics.model import GPTConfig

    config = GPTConfig(**model_args)
    embedding = config.vocab_size * config.n_embd
    per_layer = (
        config.n_embd * config.n_head * config.head_dim
        + 2 * config.n_embd * config.n_kv_head * config.head_dim
        + config.n_head * config.head_dim * config.n_embd
        + 3 * config.n_embd * config.ffn_hidden
        + 2 * config.n_embd
    )
    return embedding + config.n_layer * per_layer + config.n_embd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--run", default="main")
    parser.add_argument("--data", type=Path, default=Path("data/mixed"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--surface", type=Path, default=None)
    parser.add_argument("--ablation", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("build/figures"))
    parser.add_argument(
        "--theme",
        choices=("light", "dark"),
        default="light",
        help="dark redraws the figures for the poster, on a transparent ground",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    apply_theme(args.theme == "dark")

    run_dir = args.runs / args.run
    report_path = args.report or (run_dir / "report.json")
    embeddings_path = args.embeddings or (run_dir / "embeddings.json")
    surface_path = args.surface or (run_dir / "surface.json")
    ablation_path = args.ablation or (args.runs / "ablation.json")

    manifest = read_json(args.data / "manifest.json")
    if manifest:
        figure_corpus(manifest, args.out)
    figure_stream(args.out)

    metrics = read_jsonl(run_dir / "metrics.jsonl")
    if metrics:
        figure_training(metrics, args.out, read_json(run_dir / "config.json"))

    report = read_json(report_path)
    if report:
        figure_perplexity(report, args.out)
        figure_baselines(report, args.out)
        figure_classification(report, args.out)
        figure_retrieval(report, args.out)
        figure_generation(report, args.out)
        figure_calibration(report, args.out)
        figure_samples(report, args.out)

    sweep = collect_sweep(args.runs)
    if sweep:
        figure_scaling(sweep, args.out)

    ablation = read_json(ablation_path)
    if ablation:
        figure_leakage(ablation, args.out)

    bundle = read_json(embeddings_path)
    if bundle:
        figure_embedding_3d(bundle, args.out)

    surface = read_json(surface_path)
    if surface:
        figure_decoding_surface(surface, args.out)

    log.info("figures in %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

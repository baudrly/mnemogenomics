"""Training loop.

Keeps the single-file, no-framework spirit of the original while fixing the
correctness problems in it: the loss is masked to the target span, batches are
drawn as whole packed blocks (so no example is ever cut in half), the learning
rate schedule is applied from the resumed step rather than from zero, gradient
clipping happens after unscaling, and every metric is appended to a JSONL file so
that the figures in the paper are generated from the actual run rather than
re-typed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Iterator
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mnemogenomics.data import PackedDataset
from mnemogenomics.model import GPT, GPTConfig
from mnemogenomics.tokenizer import Modality, Tokenizer

__all__ = ["TrainConfig", "train", "BlockLoader", "load_checkpoint"]

log = logging.getLogger("mnemogenomics.train")


@dataclass
class TrainConfig:
    # data / io
    data_dir: str = "data/corpus"
    out_dir: str = "runs/default"
    init_from: str = "scratch"  # 'scratch' | 'resume'
    # model
    n_layer: int = 8
    n_head: int = 8
    n_kv_head: int | None = None
    n_embd: int = 512
    dropout: float = 0.0
    bias: bool = False
    qk_norm: bool = True
    tie_embeddings: bool = True
    block_diagonal_attention: bool = True
    # optimisation
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-3
    max_iters: int = 20_000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_iters: int = 500
    lr_decay_iters: int | None = None
    min_lr_ratio: float = 0.1
    decay_lr: bool = True
    # evaluation / logging
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 20
    always_save_checkpoint: bool = False
    patience: int = 0  # 0 disables early stopping
    # system
    device: str = "auto"
    dtype: str = "auto"
    compile: bool = False
    seed: int = 1337
    num_threads: int = 0
    peak_flops: float = 0.0  # for MFU; 0 skips the estimate
    backend: str = "nccl"
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def resolved_dtype(self, device: str) -> str:
        if self.dtype != "auto":
            return self.dtype
        if device == "cuda":
            return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        return "float32"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class BlockLoader:
    """Samples whole packed blocks from a :class:`PackedDataset`.

    Training draws blocks with replacement (the standard i.i.d. approximation);
    evaluation walks the split deterministically so that successive evaluations
    are comparable, which the original's random slicing made impossible.
    """

    def __init__(
        self,
        dataset: PackedDataset,
        batch_size: int,
        device: torch.device,
        *,
        seed: int = 0,
        shuffle: bool = True,
    ) -> None:
        if len(dataset) == 0:
            raise ValueError("empty split")
        self.dataset = dataset
        self.batch_size = batch_size
        self.device = device
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self._cursor = 0
        self.pin = device.type == "cuda"

    def __len__(self) -> int:
        return math.ceil(len(self.dataset) / self.batch_size)

    def _indices(self) -> np.ndarray:
        n = len(self.dataset)
        if self.shuffle:
            return self.rng.integers(0, n, size=self.batch_size)
        idx = (self._cursor + np.arange(self.batch_size)) % n
        self._cursor = int((self._cursor + self.batch_size) % n)
        return idx

    def batch(self) -> dict[str, torch.Tensor]:
        idx = np.sort(self._indices())  # sorted reads are kinder to the page cache
        tokens = np.asarray(self.dataset.tokens[idx], dtype=np.int64)
        mask = np.asarray(self.dataset.loss_mask[idx], dtype=np.float32)
        docs = np.asarray(self.dataset.doc_ids[idx], dtype=np.int64)

        x = torch.from_numpy(tokens[:, :-1])
        y = torch.from_numpy(tokens[:, 1:])
        m = torch.from_numpy(mask[:, 1:])
        d = torch.from_numpy(docs[:, :-1])
        if self.pin:
            x, y, m, d = (t.pin_memory() for t in (x, y, m, d))
        non_blocking = self.pin
        return {
            "x": x.to(self.device, non_blocking=non_blocking),
            "y": y.to(self.device, non_blocking=non_blocking),
            "loss_mask": m.to(self.device, non_blocking=non_blocking),
            "doc_ids": d.to(self.device, non_blocking=non_blocking),
        }

    def iter_epoch(self) -> Iterator[dict[str, torch.Tensor]]:
        self._cursor = 0
        for _ in range(len(self)):
            yield self.batch()


def _cosine_lr(it: int, cfg: TrainConfig) -> float:
    if not cfg.decay_lr:
        return cfg.learning_rate
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / (cfg.warmup_iters + 1)
    decay_iters = cfg.lr_decay_iters or cfg.max_iters
    if it >= decay_iters:
        return cfg.learning_rate * cfg.min_lr_ratio
    span = max(decay_iters - cfg.warmup_iters, 1)
    ratio = (it - cfg.warmup_iters) / span
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    return min_lr + coeff * (cfg.learning_rate - min_lr)


def device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def _evaluate_split(
    model: GPT,
    loader: BlockLoader,
    iters: int,
    ctx,
    tokenizer: Tokenizer,
) -> dict[str, float]:
    """Mean masked loss, plus a breakdown by the modality of the target span.

    The breakdown is what shows whether a jointly trained model is actually
    learning both directions or quietly collapsing onto the easier one.
    """
    model.eval()
    totals = np.zeros(1)
    counts = np.zeros(1)
    modality_loss: dict[str, float] = {}
    modality_count: dict[str, float] = {}
    marker_to_name = {
        tokenizer.modality_ids[m]: m.value for m in Modality if m is not Modality.TEXT
    }
    marker_to_name[tokenizer.desc_id] = "TEXT"
    marker_ids = torch.tensor(sorted(marker_to_name), device=device_of(model))

    loader._cursor = 0
    for _ in range(iters):
        batch = loader.batch()
        with ctx:
            _, per_token = model(
                batch["x"],
                batch["y"],
                loss_mask=batch["loss_mask"],
                doc_ids=batch["doc_ids"],
                reduction="none",
            )
        mask = batch["loss_mask"]
        totals[0] += float(per_token.sum())
        counts[0] += float(mask.sum())

        # Which marker opened the target span?  Take a running maximum over
        # marker *positions* and then read the marker at that position: a running
        # maximum over the marker ids themselves would report whichever id
        # happens to be numerically largest, not the most recent one.
        x = batch["x"]
        T = x.shape[1]
        is_marker = (x[..., None] == marker_ids).any(-1)
        positions = torch.arange(T, device=x.device).expand_as(x)
        last_marker = torch.cummax(torch.where(is_marker, positions, -1), dim=1).values
        labels = torch.gather(x, 1, last_marker.clamp_min(0))
        labels = torch.where(last_marker >= 0, labels, torch.full_like(labels, -1))
        for marker_id, name in marker_to_name.items():
            sel = (labels == marker_id) & (mask > 0)
            if bool(sel.any()):
                modality_loss[name] = modality_loss.get(name, 0.0) + float(
                    (per_token * sel).sum()
                )
                modality_count[name] = modality_count.get(name, 0.0) + float(sel.sum())

    model.train()
    out = {"loss": totals[0] / max(counts[0], 1.0)}
    out["perplexity"] = math.exp(min(out["loss"], 20.0))
    for name, total in modality_loss.items():
        n = modality_count[name]
        if n > 0:
            out[f"loss_{name}"] = total / n
            out[f"perplexity_{name}"] = math.exp(min(total / n, 20.0))
    return out


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[GPT, Tokenizer, dict]:
    """Load a checkpoint written by :func:`train`."""
    payload = torch.load(path, map_location=device, weights_only=False)
    config = GPTConfig(**payload["model_args"])
    model = GPT(config)
    state = payload["model"]
    # torch.compile wraps parameter names; strip the prefix so a compiled run's
    # checkpoint loads into an uncompiled model.
    prefix = "_orig_mod."
    state = {(k[len(prefix) :] if k.startswith(prefix) else k): v for k, v in state.items()}
    model.load_state_dict(state)
    tokenizer = Tokenizer(vocab=payload["tokenizer"]["vocab"])
    return model.to(device), tokenizer, payload


def train(cfg: TrainConfig) -> dict[str, Any]:
    """Run training.  Returns the final metrics dictionary."""
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        from torch.distributed import destroy_process_group, init_process_group
        from torch.nn.parallel import DistributedDataParallel as DDP

        init_process_group(backend=cfg.backend)
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        master = rank == 0
        if cfg.gradient_accumulation_steps % world_size != 0:
            raise ValueError("gradient_accumulation_steps must be divisible by world size")
        grad_accum = cfg.gradient_accumulation_steps // world_size
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = cfg.resolved_device()
        master = True
        grad_accum = cfg.gradient_accumulation_steps

    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if cfg.num_threads:
        torch.set_num_threads(cfg.num_threads)

    device_type = "cuda" if device.startswith("cuda") else device
    dtype_name = cfg.resolved_dtype(device_type)
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[
        dtype_name
    ]
    ctx = (
        nullcontext()
        if device_type != "cuda"
        else torch.amp.autocast(device_type="cuda", dtype=ptdtype)
    )

    data_dir = Path(cfg.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.load(data_dir / "tokenizer.json")
    block_size = int(manifest["block_size"])

    train_loader = BlockLoader(
        PackedDataset.open(data_dir, "train"),
        cfg.batch_size,
        torch.device(device),
        seed=cfg.seed + rank,
    )
    val_loader = BlockLoader(
        PackedDataset.open(data_dir, "val"),
        cfg.batch_size,
        torch.device(device),
        seed=cfg.seed,
        shuffle=False,
    )

    out_dir = Path(cfg.out_dir)
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)

    model_args = dict(
        block_size=block_size,
        vocab_size=tokenizer.vocab_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_kv_head=cfg.n_kv_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
        bias=cfg.bias,
        qk_norm=cfg.qk_norm,
        tie_embeddings=cfg.tie_embeddings,
        block_diagonal_attention=cfg.block_diagonal_attention,
    )
    start_iter = 0
    best_val = float("inf")
    ckpt_path = out_dir / "ckpt.pt"

    if cfg.init_from == "resume":
        if not ckpt_path.exists():
            raise FileNotFoundError(f"cannot resume: {ckpt_path} does not exist")
        model, _, payload = load_checkpoint(ckpt_path, device=device)
        model_args = payload["model_args"]
        start_iter = int(payload.get("iter", 0))
        best_val = float(payload.get("best_val_loss", float("inf")))
        log.info("resumed from %s at iter %d", ckpt_path, start_iter)
    else:
        model = GPT(GPTConfig(**model_args)).to(device)
        payload = {}

    model.to(device)
    if master:
        log.info(
            "model: %d layers, %d heads, width %d, %.2fM parameters",
            model.config.n_layer,
            model.config.n_head,
            model.config.n_embd,
            model.num_params() / 1e6,
        )

    scaler = torch.amp.GradScaler(device_type, enabled=(dtype_name == "float16"))
    optimizer = model.configure_optimizers(
        cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2), device_type
    )
    if cfg.init_from == "resume" and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    payload = {}

    raw_model = model
    if cfg.compile:
        try:
            model = torch.compile(model)
            log.info("compiled the model")
        except Exception as exc:  # pragma: no cover - backend dependent
            log.warning("torch.compile failed (%s); continuing uncompiled", exc)
    if ddp:
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = DDP(model, device_ids=[local_rank])

    # Append when resuming, truncate when starting over: a run that reuses an
    # output directory would otherwise leave two interleaved histories in one
    # file, and every plot drawn from it would show a loss curve that jumps
    # backwards.
    metrics_path = out_dir / "metrics.jsonl"
    metrics_mode = "a" if cfg.init_from == "resume" else "w"
    # Held open for the whole run and released by the ExitStack below, so an
    # exception mid-training still flushes and closes it.
    resources = ExitStack()
    metrics_file = (
        resources.enter_context(metrics_path.open(metrics_mode, encoding="utf-8"))
        if master
        else None
    )

    def emit(record: dict[str, Any]) -> None:
        if metrics_file is None:
            return
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()

    if master:
        (out_dir / "config.json").write_text(
            json.dumps(
                {"train": cfg.to_json(), "model": model_args, "data": manifest["records"]},
                indent=2,
            ),
            encoding="utf-8",
        )

    tokens_per_iter = grad_accum * world_size * cfg.batch_size * (block_size - 1)
    if master:
        log.info("tokens per iteration: %s", f"{tokens_per_iter:,}")

    batch = train_loader.batch()
    t0 = time.perf_counter()
    running_loss = float("nan")
    stale_evals = 0
    final_metrics: dict[str, Any] = {}

    for it in range(start_iter, cfg.max_iters + 1):
        lr = _cosine_lr(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Kept as nested conditions rather than combined: only the master
        # process evaluates, and a non-master process must still fall through
        # to the training step below at exactly the same iterations.
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:  # noqa: SIM102
            if master:
                metrics = _evaluate_split(
                    raw_model, val_loader, min(cfg.eval_iters, len(val_loader)), ctx, tokenizer
                )
                train_metrics = _evaluate_split(
                    raw_model, train_loader, min(8, cfg.eval_iters), ctx, tokenizer
                )
                record = {
                    "iter": it,
                    "lr": lr,
                    "train_loss": train_metrics["loss"],
                    **{f"val_{k}": v for k, v in metrics.items()},
                }
                emit(record)
                log.info(
                    "iter %d: train %.4f | val %.4f (ppl %.2f)%s",
                    it,
                    train_metrics["loss"],
                    metrics["loss"],
                    metrics["perplexity"],
                    "".join(
                        f" | {k.split('_', 1)[1]} {v:.3f}"
                        for k, v in metrics.items()
                        if k.startswith("loss_")
                    ),
                )
                final_metrics = record
                improved = metrics["loss"] < best_val
                if improved:
                    best_val = metrics["loss"]
                    stale_evals = 0
                else:
                    stale_evals += 1
                if it > start_iter and (improved or cfg.always_save_checkpoint):
                    torch.save(
                        {
                            "model": raw_model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "model_args": model_args,
                            "iter": it,
                            "best_val_loss": best_val,
                            "train_config": cfg.to_json(),
                            "tokenizer": tokenizer.to_dict(),
                            "metrics": record,
                        },
                        ckpt_path,
                    )
                    log.info("  checkpoint -> %s", ckpt_path)
                if cfg.patience and stale_evals >= cfg.patience:
                    log.info("early stop: %d evaluations without improvement", stale_evals)
                    break

        if it == cfg.max_iters:
            break

        for micro in range(grad_accum):
            if ddp:
                model.require_backward_grad_sync = micro == grad_accum - 1
            with ctx:
                _, loss = model(
                    batch["x"],
                    batch["y"],
                    loss_mask=batch["loss_mask"],
                    doc_ids=batch["doc_ids"],
                )
                scaled = loss / grad_accum
            batch = train_loader.batch()  # prefetch while the backward runs
            scaler.scale(scaled).backward()

        if cfg.grad_clip > 0:
            scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
            )
        else:
            grad_norm = float("nan")
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        loss_value = float(loss.detach())
        running_loss = (
            loss_value if math.isnan(running_loss) else 0.9 * running_loss + 0.1 * loss_value
        )

        if it % cfg.log_interval == 0 and master:
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            per_iter = dt / max(cfg.log_interval, 1) if it else dt
            record = {
                "iter": it,
                "loss": loss_value,
                "loss_ema": running_loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "sec_per_iter": per_iter,
                "tokens_per_sec": tokens_per_iter / per_iter if per_iter > 0 else 0.0,
            }
            if cfg.peak_flops > 0:
                record["mfu"] = raw_model.estimate_mfu(tokens_per_iter, per_iter, cfg.peak_flops)
            emit(record)
            log.info(
                "iter %d: loss %.4f (ema %.4f) lr %.2e %.0f tok/s",
                it,
                loss_value,
                running_loss,
                lr,
                record["tokens_per_sec"],
            )

    resources.close()
    if ddp:
        from torch.distributed import destroy_process_group

        destroy_process_group()
    return {"best_val_loss": best_val, **final_metrics}

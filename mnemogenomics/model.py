"""The model: a compact decoder-only transformer specialised for mixed
text/biosequence streams.

Relative to the nanoGPT architecture the project started from, this version uses
rotary position embeddings, RMSNorm, SwiGLU feed-forwards, grouped-query
attention and PyTorch's fused scaled-dot-product attention, and it adds three
things specific to the task:

* **Block-diagonal attention.**  Several packed examples share a block; attention
  is restricted to within-example positions using the ``doc_ids`` stream written
  by the data pipeline, so packing costs no cross-contamination.
* **Masked conditional loss.**  ``loss_mask`` selects the target span, making the
  reported loss a conditional log-likelihood of exactly the quantity of interest.
* **A KV cache with modality-constrained decoding hooks**, so a protein span can
  be decoded under a hard alphabet constraint (see :mod:`mnemogenomics.generate`).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["GPTConfig", "GPT", "RMSNorm", "KVCache"]


@dataclass
class GPTConfig:
    block_size: int = 512
    vocab_size: int = 128
    n_layer: int = 8
    n_head: int = 8
    #: Number of key/value heads.  ``n_kv_head < n_head`` gives grouped-query
    #: attention, which shrinks the KV cache (and therefore decode latency) at
    #: almost no quality cost.  ``None`` means multi-head (``n_kv_head = n_head``).
    n_kv_head: int | None = None
    n_embd: int = 512
    #: Hidden width of the SwiGLU feed-forward.  ``None`` picks 8/3 * n_embd
    #: rounded to a multiple of 64, which matches the parameter count of a
    #: 4x GELU MLP.
    ffn_hidden: int | None = None
    dropout: float = 0.0
    bias: bool = False
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    #: L2-normalise queries and keys before attention.  Stabilises training at
    #: high learning rates, which is what the small configurations want.
    qk_norm: bool = True
    tie_embeddings: bool = True
    block_diagonal_attention: bool = True
    #: Cap on logit magnitude (``None`` to disable).  A soft cap keeps the
    #: character-level output distribution from saturating early in training.
    logit_cap: float | None = 30.0
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd={self.n_embd} is not divisible by n_head={self.n_head}")
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head={self.n_head} is not divisible by n_kv_head={self.n_kv_head}"
            )
        if self.ffn_hidden is None:
            self.ffn_hidden = 64 * math.ceil(self.n_embd * 8 / 3 / 64)

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)  # (T, head_dim/2)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels. ``x`` is (B, n_head, T, head_dim)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.to(x.dtype)


@dataclass
class KVCache:
    """Pre-allocated key/value cache for incremental decoding."""

    key: list[torch.Tensor] = field(default_factory=list)
    value: list[torch.Tensor] = field(default_factory=list)
    length: int = 0

    @classmethod
    def allocate(
        cls,
        config: GPTConfig,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> KVCache:
        shape = (batch_size, config.n_kv_head, max_len, config.head_dim)
        return cls(
            key=[torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.n_layer)],
            value=[torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.n_layer)],
            length=0,
        )

    def reorder(self, index: torch.Tensor) -> None:
        """Reorder the batch dimension (for beam search / resampling)."""
        for i in range(len(self.key)):
            self.key[i] = self.key[i].index_select(0, index)
            self.value[i] = self.value[i].index_select(0, index)


class Attention(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        self.n_rep = config.n_head // config.n_kv_head

        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=config.bias)
        self.kv_proj = nn.Linear(
            config.n_embd, 2 * config.n_kv_head * self.head_dim, bias=config.bias
        )
        self.o_proj = nn.Linear(config.n_head * self.head_dim, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.attn_dropout_p = config.dropout
        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.norm_eps)
        else:
            self.q_norm = self.k_norm = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        cache: KVCache | None = None,
        cache_offset: int = 0,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(x).view(B, T, 2, self.n_kv_head, self.head_dim)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        present: tuple[torch.Tensor, torch.Tensor] | None = None
        if past is not None:
            # Concatenating (rather than writing into a pre-allocated buffer) is
            # what an exported graph needs: no in-place mutation, no fixed
            # maximum length.  Used by the ONNX export and the browser runtime.
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
            present = (k, v)
        elif cache is not None:
            end = cache_offset + T
            cache.key[self.layer_idx][:B, :, cache_offset:end] = k
            cache.value[self.layer_idx][:B, :, cache_offset:end] = v
            k = cache.key[self.layer_idx][:B, :, :end]
            v = cache.value[self.layer_idx][:B, :, :end]

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        out = self.resid_dropout(self.o_proj(y))
        return (out, present) if present is not None else out


class SwiGLU(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden = config.ffn_hidden
        # Gate and up projections fused into one matmul.
        self.gate_up = nn.Linear(config.n_embd, 2 * hidden, bias=config.bias)
        self.down = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * up))


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.attn = Attention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        is_causal: bool,
        cache: KVCache | None = None,
        cache_offset: int = 0,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attended = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            attn_mask=attn_mask,
            is_causal=is_causal,
            cache=cache,
            cache_offset=cache_offset,
            past=past,
        )
        if past is not None:
            attended, present = attended
        x = x + attended
        x = x + self.ffn(self.ffn_norm(x))
        return (x, present) if past is not None else x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config, i) for i in range(config.n_layer))
        self.norm = RMSNorm(config.n_embd, config.norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embed.weight

        self.apply(self._init_weights)
        # Scale the residual-path output projections by 1/sqrt(2*n_layer) so the
        # variance of the residual stream stays O(1) with depth.
        scale = (2 * config.n_layer) ** -0.5
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down.weight")):
                with torch.no_grad():
                    param.mul_(scale)

        self._rope_len = 0
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)
        # A fixed-length table, used by the traceable path.  Unlike the lazily
        # grown buffers above it is a graph constant, so a gather against it
        # survives ONNX export with the position offset as a real input.
        cos, sin = _build_rope_cache(
            config.block_size, config.head_dim, config.rope_theta, torch.device("cpu"), torch.float32
        )
        self.register_buffer("rope_cos_table", cos, persistent=False)
        self.register_buffer("rope_sin_table", sin, persistent=False)

    # ------------------------------------------------------------------ setup

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def num_params(self, *, non_embedding: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding and not self.config.tie_embeddings:
            total -= self.lm_head.weight.numel()
        return total

    def _rope(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if self._rope_len < seq_len or self.rope_cos.device != device:
            length = max(seq_len, self.config.block_size)
            cos, sin = _build_rope_cache(
                length, self.config.head_dim, self.config.rope_theta, device, torch.float32
            )
            self.rope_cos = cos
            self.rope_sin = sin
            self._rope_len = length
        return self.rope_cos[:seq_len], self.rope_sin[:seq_len]

    # ---------------------------------------------------------------- forward

    @staticmethod
    def _doc_mask(doc_ids: torch.Tensor) -> torch.Tensor:
        """Causal mask restricted to within-document positions.

        ``doc_ids == 0`` marks padding: those positions may attend nowhere and are
        attended by nobody.  Every row keeps its own diagonal entry so that
        padding rows still have one legal key and SDPA does not produce NaNs from
        an all-masked row.
        """
        B, T = doc_ids.shape
        same = doc_ids[:, :, None] == doc_ids[:, None, :]
        valid = doc_ids[:, :, None] != 0
        causal = torch.ones(T, T, dtype=torch.bool, device=doc_ids.device).tril()
        mask = same & valid & causal[None]
        eye = torch.eye(T, dtype=torch.bool, device=doc_ids.device)[None]
        return (mask | eye).unsqueeze(1)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        loss_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        cache: KVCache | None = None,
        cache_offset: int = 0,
        return_hidden: bool = False,
        reduction: Literal["mean", "none"] = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        B, T = idx.shape
        if self.config.block_size < T and cache is None:
            raise ValueError(f"sequence of {T} exceeds block_size={self.config.block_size}")

        x = self.drop(self.embed(idx))
        total_len = cache_offset + T
        cos_all, sin_all = self._rope(max(total_len, T), x.device, x.dtype)
        cos, sin = cos_all[cache_offset:total_len], sin_all[cache_offset:total_len]

        if cache is not None:
            # Incremental decode: queries attend to the whole cached prefix.
            # One query step is trivially causal; a multi-token prefill needs an
            # explicit causal mask over the (T, total_len) window.
            if T == 1:
                attn_mask, is_causal = None, False
            else:
                q_pos = torch.arange(cache_offset, total_len, device=idx.device)[:, None]
                k_pos = torch.arange(total_len, device=idx.device)[None, :]
                attn_mask = (k_pos <= q_pos)[None, None]
                is_causal = False
        elif doc_ids is not None and self.config.block_diagonal_attention:
            attn_mask, is_causal = self._doc_mask(doc_ids), False
        else:
            attn_mask, is_causal = None, True

        for block in self.blocks:
            x = block(
                x,
                cos,
                sin,
                attn_mask=attn_mask,
                is_causal=is_causal,
                cache=cache,
                cache_offset=cache_offset,
            )
        hidden = self.norm(x)
        if cache is not None:
            cache.length = total_len

        if targets is None:
            # Inference: only the final position's logits are needed.
            logits = self.lm_head(hidden if return_hidden else hidden[:, -1:, :])
            logits = self._cap(logits)
            return (logits, None, hidden) if return_hidden else (logits, None)

        logits = self._cap(self.lm_head(hidden))
        loss = self._loss(logits, targets, loss_mask, reduction=reduction)
        return (logits, loss, hidden) if return_hidden else (logits, loss)

    def forward_with_past(
        self,
        idx: torch.Tensor,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        offset: torch.Tensor | int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Stateless cached forward, suitable for tracing to ONNX.

        Takes and returns the key/value tensors explicitly instead of mutating a
        buffer, so the exported graph has no fixed context limit and the browser
        runtime can keep the cache on its own side.  Returns the logits of the
        final position only.

        ``offset`` is the number of cached positions, and is passed as a *tensor*
        by the exporter: read from ``past[0][0].shape`` it would be frozen into
        the traced graph as the length seen during tracing, and every decode step
        past that length would be given the wrong rotary positions.  Two shapes
        are supported, which is all a decoder needs: a prefill of ``T`` tokens at
        ``offset == 0``, and single-token steps at any offset.
        """
        B, T = idx.shape
        if offset is None:
            offset = 0 if past is None else int(past[0][0].shape[2])
        offset_t = (
            offset
            if isinstance(offset, torch.Tensor)
            else torch.tensor(offset, dtype=torch.long, device=idx.device)
        )
        x = self.embed(idx)
        positions = offset_t.reshape(1).to(torch.long) + torch.arange(T, device=idx.device)
        cos = self.rope_cos_table.index_select(0, positions)
        sin = self.rope_sin_table.index_select(0, positions)

        if T == 1:
            attn_mask, is_causal = None, False
        else:
            # A multi-token call is a prefill from an empty cache, so plain
            # causal masking over the window is correct.
            attn_mask, is_causal = None, True

        presents: list[tuple[torch.Tensor, torch.Tensor]] = []
        empty = torch.zeros(
            (B, self.config.n_kv_head, 0, self.config.head_dim),
            device=x.device,
            dtype=x.dtype,
        )
        for i, block in enumerate(self.blocks):
            layer_past = past[i] if past is not None else (empty, empty)
            x, present = block(
                x, cos, sin, attn_mask=attn_mask, is_causal=is_causal, past=layer_past
            )
            presents.append(present)
        hidden = self.norm(x[:, -1:, :])
        return self._cap(self.lm_head(hidden)), presents

    def _cap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.config.logit_cap
        if cap is None:
            return logits
        return torch.tanh(logits / cap) * cap

    def _loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor | None,
        *,
        reduction: Literal["mean", "none"],
    ) -> torch.Tensor:
        flat_logits = logits.reshape(-1, logits.size(-1)).float()
        flat_targets = targets.reshape(-1)
        if loss_mask is None:
            if reduction == "none":
                return F.cross_entropy(flat_logits, flat_targets, reduction="none").view_as(
                    targets
                )
            return F.cross_entropy(flat_logits, flat_targets)
        per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        mask = loss_mask.reshape(-1).to(per_token.dtype)
        if reduction == "none":
            return (per_token * mask).view_as(targets)
        denom = mask.sum().clamp_min(1.0)
        return (per_token * mask).sum() / denom

    # ------------------------------------------------------------ embeddings

    @torch.no_grad()
    def embed_tokens(
        self, idx: torch.Tensor, *, attention_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Mean-pooled final hidden state: a fixed-width representation of a stream.

        Pooling over the whole (unpadded) prefix rather than taking the last
        position gives a representation that does not depend on how the stream was
        terminated, which is what makes these vectors usable for retrieval.
        """
        _, _, hidden = self.forward(idx, torch.zeros_like(idx), return_hidden=True)
        if attention_lengths is None:
            return hidden.mean(dim=1)
        T = idx.size(1)
        positions = torch.arange(T, device=idx.device)[None, :]
        mask = (positions < attention_lengths[:, None]).to(hidden.dtype)
        return (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1.0)

    # ------------------------------------------------------------- optimiser

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float],
        device_type: str,
    ) -> torch.optim.Optimizer:
        """AdamW with decay only on matrices (not norms, biases or embeddings)."""
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() < 2 or name.endswith("norm.weight") or "embed" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused_ok = "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if fused_ok and device_type == "cuda" else {}
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **extra)

    def estimate_flops_per_token(self) -> float:
        """Forward+backward FLOPs per token (6*N plus the attention term)."""
        cfg = self.config
        n = self.num_params(non_embedding=False)
        return 6 * n + 12 * cfg.n_layer * cfg.n_head * cfg.head_dim * cfg.block_size

    def estimate_mfu(self, tokens_per_iter: int, dt: float, peak_flops: float) -> float:
        if dt <= 0 or peak_flops <= 0:
            return float("nan")
        return (self.estimate_flops_per_token() * tokens_per_iter / dt) / peak_flops

    # -------------------------------------------------------------- resizing

    def crop_block_size(self, block_size: int) -> None:
        if block_size > self.config.block_size:
            raise ValueError("cannot grow block_size (RoPE allows it, but the check is explicit)")
        self.config.block_size = block_size
        self._rope_len = 0

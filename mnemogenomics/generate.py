"""Sampling, constrained decoding and likelihood scoring.

Two capabilities here are what turn the model from a text generator into
something usable:

**Alphabet-constrained decoding.**  When the stream is inside a ``[PROTEIN]``
span, only amino-acid characters (plus the terminators) are legal.  Masking the
remaining logits to ``-inf`` makes every generated sequence syntactically valid by
construction, instead of hoping the model learns to avoid emitting a comma in the
middle of a peptide.

**Scoring.**  ``log p(sequence | description)`` and ``log p(description |
sequence)`` are available directly, which gives zero-shot classification and
retrieval without any task-specific head: to label a sequence, score it against
each candidate description and take the arg-max.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from mnemogenomics.model import GPT, KVCache
from mnemogenomics.tokenizer import Modality, Task, Tokenizer

__all__ = ["GenerationConfig", "Generator", "GenerationResult"]

log = logging.getLogger("mnemogenomics.generate")


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 0.95
    #: Multiplicative penalty on the logits of tokens already present in the
    #: generated span.  Values above 1 discourage the low-complexity repeats that
    #: character-level models fall into.
    repetition_penalty: float = 1.0
    #: Window of recent tokens the repetition penalty looks at (0 = whole span).
    repetition_window: int = 64
    min_new_tokens: int = 1
    constrain_alphabet: bool = True
    seed: int | None = None
    greedy: bool = False


@dataclass
class GenerationResult:
    text: str
    token_ids: np.ndarray
    logprob: float
    mean_logprob: float
    finished: bool
    #: Per-token log-probability of the emitted tokens, for colouring output.
    token_logprobs: np.ndarray
    #: Mean probability mass the *unconstrained* distribution placed outside the
    #: target alphabet, averaged over steps. This is what the alphabet
    #: constraint actually removes: whether a sample escapes the alphabet is a
    #: coarse proxy, and for a well-trained model it almost never does even
    #: though the mass is non-zero.
    illegal_mass: float = 0.0
    #: Fraction of steps at which the most likely token was illegal.
    illegal_argmax_fraction: float = 0.0


class Generator:
    """Decoding and scoring front-end for a trained :class:`GPT`."""

    def __init__(
        self,
        model: GPT,
        tokenizer: Tokenizer,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model.eval().to(device)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype or next(model.parameters()).dtype
        self._masks: dict[tuple[Modality, bool], torch.Tensor] = {}

    # ------------------------------------------------------------ constraints

    def _allowed_mask(self, modality: Modality, *, allow_stop: bool) -> torch.Tensor:
        key = (modality, allow_stop)
        cached = self._masks.get(key)
        if cached is None:
            allowed = self.tokenizer.allowed_ids(modality, allow_eos=allow_stop)
            cached = torch.from_numpy(allowed).to(self.device)
            self._masks[key] = cached
        return cached

    # ---------------------------------------------------------------- decode

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: np.ndarray | Sequence[int],
        *,
        target_modality: Modality,
        config: GenerationConfig | None = None,
        num_samples: int = 1,
    ) -> list[GenerationResult]:
        """Sample ``num_samples`` continuations of ``prompt_ids``.

        All samples share one prefill and one batched decode loop, so sampling
        several candidates costs far less than calling this repeatedly.
        """
        config = config or GenerationConfig()
        tok = self.tokenizer
        generator = None
        if config.seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(config.seed)

        prompt = torch.as_tensor(np.asarray(prompt_ids, dtype=np.int64), device=self.device)
        if prompt.dim() == 1:
            prompt = prompt[None, :]
        prompt = prompt.expand(num_samples, -1).contiguous()
        B, prompt_len = prompt.shape

        max_len = min(prompt_len + config.max_new_tokens, self.model.config.block_size)
        budget = max_len - prompt_len
        if budget <= 0:
            raise ValueError(
                f"prompt of {prompt_len} tokens leaves no room under "
                f"block_size={self.model.config.block_size}"
            )

        cache = KVCache.allocate(self.model.config, B, max_len, self.device, self.dtype)
        logits, _ = self.model(prompt, cache=cache, cache_offset=0)
        next_logits = logits[:, -1, :]

        emitted = torch.zeros((B, budget), dtype=torch.long, device=self.device)
        emitted_logprobs = torch.zeros((B, budget), dtype=torch.float32, device=self.device)
        illegal_mass = torch.zeros((B, budget), dtype=torch.float32, device=self.device)
        illegal_argmax = torch.zeros((B, budget), dtype=torch.float32, device=self.device)
        alive = torch.ones(B, dtype=torch.bool, device=self.device)
        lengths = torch.zeros(B, dtype=torch.long, device=self.device)

        for step in range(budget):
            allow_stop = step + 1 > config.min_new_tokens
            scores = next_logits.float()

            # Measured before any masking, so it reports what the model would
            # have done unaided.
            legal = self._allowed_mask(target_modality, allow_stop=True)
            raw = torch.softmax(scores, dim=-1)
            illegal_mass[:, step] = raw.masked_fill(legal[None, :], 0.0).sum(-1)
            illegal_argmax[:, step] = (~legal[scores.argmax(-1)]).float()

            if config.constrain_alphabet:
                mask = self._allowed_mask(target_modality, allow_stop=allow_stop)
                scores = scores.masked_fill(~mask[None, :], float("-inf"))
            elif not allow_stop:
                scores[:, tok.eos_id] = float("-inf")

            if config.repetition_penalty != 1.0 and step > 0:
                start = 0
                if config.repetition_window:
                    start = max(0, step - config.repetition_window)
                window = emitted[:, start:step]
                gathered = scores.gather(1, window)
                penalised = torch.where(
                    gathered > 0,
                    gathered / config.repetition_penalty,
                    gathered * config.repetition_penalty,
                )
                scores.scatter_(1, window, penalised)

            logprobs = F.log_softmax(scores, dim=-1)
            if config.greedy:
                nxt = scores.argmax(dim=-1)
            else:
                nxt = self._sample(scores, config, generator)

            step_logprob = logprobs.gather(1, nxt[:, None]).squeeze(1)
            nxt = torch.where(alive, nxt, torch.full_like(nxt, tok.pad_id))
            emitted[:, step] = nxt
            emitted_logprobs[:, step] = torch.where(
                alive, step_logprob, torch.zeros_like(step_logprob)
            )
            lengths += alive.long()
            alive = alive & (nxt != tok.eos_id) & (nxt != tok.sep_id)
            if not bool(alive.any()):
                break

            logits, _ = self.model(nxt[:, None], cache=cache, cache_offset=prompt_len + step)
            next_logits = logits[:, -1, :]

        results: list[GenerationResult] = []
        for b in range(B):
            n = int(lengths[b])
            ids = emitted[b, :n].cpu().numpy()
            lps = emitted_logprobs[b, :n].cpu().numpy()
            mass = illegal_mass[b, :n].cpu().numpy()
            argmax_bad = illegal_argmax[b, :n].cpu().numpy()
            finished = n < budget or (n > 0 and int(ids[-1]) == tok.eos_id)
            keep = np.array([i not in tok.special_ids for i in ids], dtype=bool)
            text = tok.decode(ids[keep].tolist())
            total = float(lps.sum())
            results.append(
                GenerationResult(
                    text=text,
                    token_ids=ids,
                    logprob=total,
                    mean_logprob=total / max(n, 1),
                    finished=finished,
                    token_logprobs=lps,
                    illegal_mass=float(mass.mean()) if n else 0.0,
                    illegal_argmax_fraction=float(argmax_bad.mean()) if n else 0.0,
                )
            )
        return results

    @staticmethod
    def _sample(
        scores: torch.Tensor, config: GenerationConfig, generator: torch.Generator | None
    ) -> torch.Tensor:
        scores = scores / max(config.temperature, 1e-5)
        if config.top_k and config.top_k > 0:
            k = min(config.top_k, scores.size(-1))
            threshold = scores.topk(k, dim=-1).values[..., -1, None]
            scores = scores.masked_fill(scores < threshold, float("-inf"))
        if 0.0 < config.top_p < 1.0:
            ordered, index = scores.sort(dim=-1, descending=True)
            cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
            # Keep the smallest prefix whose mass reaches top_p (always >= 1 token).
            drop = cumulative - ordered.softmax(dim=-1) >= config.top_p
            drop[..., 0] = False
            ordered = ordered.masked_fill(drop, float("-inf"))
            scores = torch.full_like(scores, float("-inf")).scatter_(-1, index, ordered)
        probs = scores.softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)

    # --------------------------------------------------------------- high level

    #: Shortest description worth generating; the sequence prompt is trimmed only
    #: once it would leave less room than this.
    MIN_DESCRIPTION_TOKENS = 48

    def describe(
        self,
        sequence: str,
        *,
        modality: Modality | None = None,
        config: GenerationConfig | None = None,
        num_samples: int = 1,
    ) -> list[GenerationResult]:
        """sequence -> description.

        The *input* takes priority over the generation budget here: a caller who
        leaves ``max_new_tokens`` at its default should not silently have their
        sequence truncated to a stub to make room for 256 tokens of description
        that no description will ever need.  The sequence is kept whole where it
        fits and the budget is shrunk to what is left; only if that would leave
        less than :attr:`MIN_DESCRIPTION_TOKENS` is the sequence trimmed, and the
        trimming is logged.
        """
        from mnemogenomics.data import detect_modality

        config = config or GenerationConfig()
        modality = modality or detect_modality(sequence.upper()) or Modality.PROTEIN
        sequence = "".join(sequence.upper().split())
        block = self.model.config.block_size
        overhead = 5  # BOS, task, modality, SEP, DESC

        room = block - overhead - self.MIN_DESCRIPTION_TOKENS
        if len(sequence) > room:
            log.info(
                "trimming the %d-residue input to %d so that at least %d tokens "
                "remain for the description (context is %d)",
                len(sequence),
                room,
                self.MIN_DESCRIPTION_TOKENS,
                block,
            )
            sequence = sequence[:room]

        prompt = self.tokenizer.build_prompt(
            task=Task.SEQ2DESC, modality=modality, sequence=sequence
        )
        budget = min(config.max_new_tokens, block - prompt.size - 1)
        if budget != config.max_new_tokens:
            config = replace(config, max_new_tokens=budget)
        return self.generate(
            prompt, target_modality=Modality.TEXT, config=config, num_samples=num_samples
        )

    def synthesise(
        self,
        description: str,
        *,
        modality: Modality,
        config: GenerationConfig | None = None,
        num_samples: int = 1,
    ) -> list[GenerationResult]:
        """description -> sequence."""
        prompt = self.tokenizer.build_prompt(
            task=Task.DESC2SEQ, modality=modality, description=description.lower()
        )
        return self.generate(
            prompt, target_modality=modality, config=config, num_samples=num_samples
        )

    # ---------------------------------------------------------------- scoring

    @torch.no_grad()
    def score(
        self,
        pairs: Sequence[tuple[str, str, Modality]],
        *,
        task: Task,
        batch_size: int = 16,
        length_normalise: bool = True,
    ) -> np.ndarray:
        """Score ``(description, sequence, modality)`` triples.

        Returns ``log p(target | prompt)``, optionally divided by the target
        length.  Length normalisation matters whenever the candidates differ in
        length -- an unnormalised score systematically prefers the shortest
        candidate, which is the single most common way a scoring-based classifier
        goes wrong.
        """
        tok = self.tokenizer
        block = self.model.config.block_size
        out = np.zeros(len(pairs), dtype=np.float64)

        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            built = []
            for description, sequence, modality in chunk:
                tokens, mask = tok.build_example(
                    description.lower(), sequence.upper(), modality, task
                )
                if tokens.size > block:
                    # Trim the *target*, never the prompt. Trimming the prompt
                    # was the original behaviour and it is wrong: for a 1400-nt
                    # coding sequence it deletes the description entirely, and
                    # the "conditional" likelihood that comes back is really an
                    # unconditional one -- which is how a conditional model
                    # ended up scoring worse than an unconditional n-gram.
                    # The score is then the likelihood of a prefix of the
                    # target, which is a well-defined conditional quantity.
                    overflow = tokens.size - block
                    seq = sequence.upper()
                    desc = description.lower()
                    if task is Task.DESC2SEQ:
                        seq = seq[: max(1, len(seq) - overflow)]
                    else:
                        desc = desc[: max(1, len(desc) - overflow)]
                    tokens, mask = tok.build_example(desc, seq, modality, task)
                    if tokens.size > block:
                        # The prompt alone overflows; nothing can be scored
                        # faithfully, so trim it and record that we did.
                        log.warning(
                            "prompt of %d tokens exceeds the %d-token context; "
                            "the score is of a truncated prompt",
                            tokens.size,
                            block,
                        )
                        tokens, mask = tokens[:block], mask[:block]
                built.append((tokens, mask))

            width = max(t.size for t, _ in built)
            x = np.full((len(built), width), tok.pad_id, dtype=np.int64)
            m = np.zeros((len(built), width), dtype=np.float32)
            for i, (tokens, mask) in enumerate(built):
                x[i, : tokens.size] = tokens
                m[i, : mask.size] = mask

            xt = torch.from_numpy(x).to(self.device)
            mt = torch.from_numpy(m).to(self.device)
            inputs, targets = xt[:, :-1], xt[:, 1:]
            target_mask = mt[:, 1:]
            logits, _ = self.model(inputs, torch.zeros_like(targets), return_hidden=False)
            logprobs = F.log_softmax(logits.float(), dim=-1)
            picked = logprobs.gather(2, targets[..., None]).squeeze(-1) * target_mask
            totals = picked.sum(dim=1)
            if length_normalise:
                totals = totals / target_mask.sum(dim=1).clamp_min(1.0)
            out[start : start + len(built)] = totals.cpu().numpy()
        return out

    def calibrate_candidates(
        self,
        candidates: Sequence[str],
        null_inputs: Sequence[tuple[str, Modality]],
        *,
        length_normalise: bool = True,
    ) -> np.ndarray:
        """Estimate each candidate's *unconditional* log-likelihood.

        ``log p(c | x)`` is dominated by how common the string ``c`` is, not by
        how well it fits ``x``: on this corpus the candidate ``"protein"`` wins
        for almost every input simply because most descriptions say it. The
        standard remedy is to score the pointwise mutual information
        ``log p(c | x) - log p(c)``, and ``log p(c)`` is estimated here by
        averaging ``log p(c | x')`` over a sample of unrelated inputs drawn from
        the same corpus.

        Computed once per candidate set, not once per query.
        """
        if not null_inputs:
            return np.zeros(len(candidates), dtype=np.float64)
        pairs = [
            (candidate, sequence, modality)
            for candidate in candidates
            for sequence, modality in null_inputs
        ]
        scores = self.score(pairs, task=Task.SEQ2DESC, length_normalise=length_normalise)
        return scores.reshape(len(candidates), len(null_inputs)).mean(axis=1)

    def classify(
        self,
        sequence: str,
        candidates: Sequence[str],
        *,
        modality: Modality,
        length_normalise: bool = True,
        calibration: np.ndarray | None = None,
        use_reverse: bool = True,
    ) -> np.ndarray:
        """Zero-shot label scores for one sequence against ``candidates``.

        ``calibration`` is the per-candidate ``log p(c)`` from
        :meth:`calibrate_candidates`; subtracting it turns the score into a
        pointwise mutual information and is what makes the ranking depend on the
        input rather than on which candidate string is most common. Passing
        ``None`` gives the uncalibrated score, which is useful only to
        demonstrate how badly it does.

        ``use_reverse`` adds ``log p(sequence | description)``. It carries
        little signal in this formulation --- the modality marker in the prompt
        already fixes most of the residue distribution, so the term is nearly
        constant across candidates --- but it is kept available and measured
        rather than assumed away.
        """
        pairs = [(c, sequence, modality) for c in candidates]
        scores = self.score(pairs, task=Task.SEQ2DESC, length_normalise=length_normalise)
        if calibration is not None:
            scores = scores - np.asarray(calibration, dtype=np.float64)
        if use_reverse:
            reverse = self.score(pairs, task=Task.DESC2SEQ, length_normalise=length_normalise)
            # Centred, so it contributes only its variation across candidates.
            scores = scores + (reverse - reverse.mean())
        return scores

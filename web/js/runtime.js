/**
 * Browser inference runtime.
 *
 * Runs the exported ONNX graphs with a key/value cache, so decoding is O(T)
 * rather than the O(T^2) of re-running a stateless graph per token.  Sampling
 * mirrors `mnemogenomics/generate.py`: temperature, top-k, nucleus, repetition
 * penalty, a minimum length, and -- the part that matters most for output
 * quality -- hard alphabet constraints, so a protein span can only ever emit
 * amino acids.
 *
 * `ort` is injected rather than imported, which keeps this module runnable
 * outside a browser (the test suite drives it under Node with the same
 * onnxruntime-web build).
 */

import { TASKS, Tokenizer, detectModality } from "./tokenizer.js";

/** Deterministic PRNG, so a seed reproduces a sample exactly. */
function mulberry32(seed) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const DEFAULT_OPTIONS = {
  maxNewTokens: 220,
  temperature: 0.8,
  topK: 0,
  topP: 0.95,
  repetitionPenalty: 1.05,
  repetitionWindow: 64,
  minNewTokens: 8,
  constrainAlphabet: true,
  greedy: false,
  seed: null,
};

export class Runtime {
  constructor({ ort, manifest, tokenizer, cachedSession, statelessSession, baseUrl }) {
    this.ort = ort;
    this.manifest = manifest;
    this.tokenizer = tokenizer;
    this.cached = cachedSession;
    this.stateless = statelessSession;
    this.baseUrl = baseUrl;
    this.config = manifest.model;
    this.pastNames = [];
    this.presentNames = [];
    for (let layer = 0; layer < this.config.n_layer; layer += 1) {
      this.pastNames.push(`past_${layer}_key`, `past_${layer}_value`);
      this.presentNames.push(`present_${layer}_key`, `present_${layer}_value`);
    }
  }

  static async load({ ort, baseUrl = "./model/", fetchImpl = fetch, onProgress = () => {} }) {
    const join = (name) => `${baseUrl}${name}`;
    onProgress("manifest");
    const manifestResponse = await fetchImpl(join("manifest.json"));
    if (!manifestResponse.ok) throw new Error(`no manifest at ${join("manifest.json")}`);
    const manifest = await manifestResponse.json();

    onProgress("tokenizer");
    const tokenizer = await Tokenizer.load(join("tokenizer.json"), fetchImpl);

    const options = {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    };
    const loadGraph = async (name) => {
      const response = await fetchImpl(join(name));
      if (!response.ok) throw new Error(`cannot fetch ${name}: ${response.status}`);
      const bytes = new Uint8Array(await response.arrayBuffer());
      return ort.InferenceSession.create(bytes, options);
    };

    let cachedSession = null;
    if (manifest.graphs.cached) {
      onProgress("decoder");
      try {
        cachedSession = await loadGraph(manifest.graphs.cached);
      } catch (error) {
        console.warn("cached graph unavailable, falling back to the stateless one", error);
      }
    }
    let statelessSession = null;
    if (!cachedSession) {
      if (!manifest.graphs.stateless) {
        // An int8 bundle ships the cached graph alone: carrying a second copy
        // of the weights would undo the size saving that is its whole point.
        throw new Error(
          "this bundle ships only the key/value-cached graph, and this runtime " +
            "could not load it"
        );
      }
      onProgress("decoder");
      statelessSession = await loadGraph(manifest.graphs.stateless);
    }

    return new Runtime({
      ort,
      manifest,
      tokenizer,
      cachedSession,
      statelessSession,
      baseUrl,
    });
  }

  get usesCache() {
    return this.cached !== null;
  }

  get blockSize() {
    return this.config.block_size;
  }

  // ----------------------------------------------------------------- plumbing

  _emptyPast(batch = 1) {
    const { n_kv_head: heads, head_dim: dim } = this.config;
    const feeds = {};
    for (const name of this.pastNames) {
      feeds[name] = new this.ort.Tensor("float32", new Float32Array(0), [batch, heads, 0, dim]);
    }
    return feeds;
  }

  /**
   * One forward pass.  `offset` is the number of already-cached positions; it is
   * a graph input rather than something inferred from the cache tensors, because
   * the rotary positions depend on it and a traced graph would otherwise freeze
   * the value seen at export time.
   */
  async _step(tokenIds, past, offset) {
    const length = tokenIds.length;
    const input = new this.ort.Tensor(
      "int64",
      BigInt64Array.from(tokenIds, (value) => BigInt(value)),
      [1, length]
    );
    if (!this.usesCache) {
      const output = await this.stateless.run({ input_ids: input });
      return { logits: output.logits.data, past: null };
    }
    const feeds = {
      input_ids: input,
      offset: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(offset)]), []),
      ...(past ?? this._emptyPast()),
    };
    const output = await this.cached.run(feeds);
    const nextPast = {};
    for (let i = 0; i < this.pastNames.length; i += 1) {
      nextPast[this.pastNames[i]] = output[this.presentNames[i]];
    }
    return { logits: output.logits.data, past: nextPast };
  }

  // ----------------------------------------------------------------- sampling

  static _applyPenalty(logits, history, penalty) {
    if (penalty === 1) return;
    for (const id of history) {
      logits[id] = logits[id] > 0 ? logits[id] / penalty : logits[id] * penalty;
    }
  }

  static _softmaxInPlace(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i += 1) if (logits[i] > max) max = logits[i];
    let sum = 0;
    for (let i = 0; i < logits.length; i += 1) {
      logits[i] = Math.exp(logits[i] - max);
      sum += logits[i];
    }
    for (let i = 0; i < logits.length; i += 1) logits[i] /= sum;
    return logits;
  }

  /** Log-softmax, returned as a new array (the caller keeps the raw logits). */
  static logSoftmax(logits) {
    let max = -Infinity;
    for (let i = 0; i < logits.length; i += 1) if (logits[i] > max) max = logits[i];
    let sum = 0;
    for (let i = 0; i < logits.length; i += 1) sum += Math.exp(logits[i] - max);
    const offset = max + Math.log(sum);
    const out = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i += 1) out[i] = logits[i] - offset;
    return out;
  }

  static _sample(logits, options, random) {
    const scores = Float32Array.from(logits);
    const temperature = Math.max(options.temperature, 1e-5);
    for (let i = 0; i < scores.length; i += 1) scores[i] /= temperature;

    if (options.topK > 0 && options.topK < scores.length) {
      const sorted = Array.from(scores).sort((a, b) => b - a);
      const threshold = sorted[options.topK - 1];
      for (let i = 0; i < scores.length; i += 1) {
        if (scores[i] < threshold) scores[i] = -Infinity;
      }
    }

    const probabilities = Runtime._softmaxInPlace(scores);
    let order = null;
    if (options.topP > 0 && options.topP < 1) {
      order = Array.from(probabilities.keys()).sort((a, b) => probabilities[b] - probabilities[a]);
      let cumulative = 0;
      let cutoff = order.length;
      for (let rank = 0; rank < order.length; rank += 1) {
        cumulative += probabilities[order[rank]];
        if (cumulative >= options.topP) {
          cutoff = rank + 1; // keep the token that crossed the threshold
          break;
        }
      }
      const keep = new Set(order.slice(0, Math.max(cutoff, 1)));
      let renormalised = 0;
      for (let i = 0; i < probabilities.length; i += 1) {
        if (!keep.has(i)) probabilities[i] = 0;
        else renormalised += probabilities[i];
      }
      for (let i = 0; i < probabilities.length; i += 1) probabilities[i] /= renormalised;
    }

    const draw = random();
    let accumulated = 0;
    for (let i = 0; i < probabilities.length; i += 1) {
      accumulated += probabilities[i];
      if (draw <= accumulated) return i;
    }
    // Floating-point shortfall: fall back to the most likely token.
    let best = 0;
    for (let i = 1; i < probabilities.length; i += 1) {
      if (probabilities[i] > probabilities[best]) best = i;
    }
    return best;
  }

  static _argmax(logits) {
    let best = 0;
    for (let i = 1; i < logits.length; i += 1) if (logits[i] > logits[best]) best = i;
    return best;
  }

  // --------------------------------------------------------------- generation

  /**
   * Sample a continuation.
   *
   * @param {object} spec
   * @param {string} spec.task one of `TASKS`
   * @param {string} spec.modality target modality for a D2S run; source modality for S2D
   * @param {string} spec.text the description or the sequence
   * @param {object} [spec.options] see `DEFAULT_OPTIONS`
   * @param {(event: object) => void} [spec.onToken] called per emitted token
   */
  async generate({ task, modality, text, options = {}, onToken = null, signal = null }) {
    const settings = { ...DEFAULT_OPTIONS, ...options };
    const tokenizer = this.tokenizer;
    const targetModality = task === TASKS.DESC2SEQ ? modality : "TEXT";

    const room = this.blockSize - settings.maxNewTokens - 8;
    const trimmed = text.length > room && room > 8 ? text.slice(0, room) : text;
    const prompt = tokenizer.buildPrompt({
      task,
      modality,
      description: task === TASKS.DESC2SEQ ? trimmed : undefined,
      sequence: task === TASKS.SEQ2DESC ? trimmed.replace(/\s+/g, "") : undefined,
    });
    if (prompt.length >= this.blockSize) {
      throw new Error(`prompt of ${prompt.length} tokens does not fit in ${this.blockSize}`);
    }
    const budget = Math.min(settings.maxNewTokens, this.blockSize - prompt.length);
    const random = mulberry32(settings.seed ?? (Math.random() * 2 ** 32) >>> 0);

    const started = (typeof performance !== "undefined" ? performance : Date).now();
    const emitted = [];
    const logprobs = [];
    let finished = false;

    // Prefill the whole prompt in one pass, then step one token at a time.
    let { logits, past } = await this._step(prompt, null, 0);
    let context = prompt.slice();

    for (let step = 0; step < budget; step += 1) {
      if (signal?.aborted) break;
      const allowStop = step + 1 > settings.minNewTokens;
      const scores = Float32Array.from(logits);

      if (settings.constrainAlphabet) {
        const mask = tokenizer.allowedIds(targetModality, { allowStop });
        for (let i = 0; i < scores.length; i += 1) if (!mask[i]) scores[i] = -Infinity;
      } else if (!allowStop) {
        scores[tokenizer.eosId] = -Infinity;
        scores[tokenizer.sepId] = -Infinity;
      }

      if (settings.repetitionPenalty !== 1 && emitted.length > 0) {
        const start = settings.repetitionWindow
          ? Math.max(0, emitted.length - settings.repetitionWindow)
          : 0;
        Runtime._applyPenalty(scores, emitted.slice(start), settings.repetitionPenalty);
      }

      const logProbabilities = Runtime.logSoftmax(scores);
      const next = settings.greedy
        ? Runtime._argmax(scores)
        : Runtime._sample(scores, settings, random);
      const logprob = logProbabilities[next];

      if (next === tokenizer.eosId || next === tokenizer.sepId) {
        finished = true;
        break;
      }
      emitted.push(next);
      logprobs.push(logprob);
      if (onToken) {
        onToken({
          id: next,
          character: tokenizer.decode([next]),
          logprob,
          probability: Math.exp(logprob),
          index: emitted.length - 1,
        });
      }
      context.push(next);

      if (this.usesCache) {
        ({ logits, past } = await this._step([next], past, context.length - 1));
      } else {
        // Stateless fallback: re-run the whole prefix.
        ({ logits } = await this._step(context, null, 0));
      }
      // Yield to the event loop so the UI stays responsive.
      if (step % 8 === 7) await new Promise((resolve) => setTimeout(resolve, 0));
    }

    const elapsed = (typeof performance !== "undefined" ? performance : Date).now() - started;
    const total = logprobs.reduce((a, b) => a + b, 0);
    return {
      text: tokenizer.decode(emitted),
      tokenIds: emitted,
      logprobs,
      logprob: total,
      meanLogprob: emitted.length ? total / emitted.length : 0,
      perplexity: emitted.length ? Math.exp(-total / emitted.length) : NaN,
      finished,
      promptLength: prompt.length,
      elapsedMs: elapsed,
      tokensPerSecond: emitted.length / (elapsed / 1000),
    };
  }

  /**
   * `log p(target | prompt)`, by teacher forcing through the cache.
   *
   * Each target token is fed in turn and its own log-probability read off the
   * distribution produced by the tokens before it, which is the same quantity
   * `generate.score` computes in Python.
   */
  async score({ task, modality, description, sequence, lengthNormalise = true }) {
    const tokenizer = this.tokenizer;
    const { tokens, targetStart } = tokenizer.buildExample({
      task,
      modality,
      description,
      sequence: sequence?.replace(/\s+/g, ""),
    });
    const capped = tokens.slice(0, this.blockSize);
    if (targetStart >= capped.length) return { logprob: -Infinity, nTokens: 0 };

    let { logits, past } = await this._step(capped.slice(0, targetStart), null, 0);
    let total = 0;
    let count = 0;
    for (let position = targetStart; position < capped.length; position += 1) {
      const logProbabilities = Runtime.logSoftmax(logits);
      total += logProbabilities[capped[position]];
      count += 1;
      if (position + 1 >= capped.length) break;
      if (this.usesCache) {
        ({ logits, past } = await this._step([capped[position]], past, position));
      } else {
        ({ logits } = await this._step(capped.slice(0, position + 1), null, 0));
      }
    }
    return {
      logprob: lengthNormalise ? total / Math.max(count, 1) : total,
      total,
      nTokens: count,
    };
  }

  /**
   * Estimate each candidate's unconditional log-likelihood.
   *
   * `log p(c | x)` is dominated by how common the string `c` is rather than by
   * how well it fits `x`, so the raw score picks the same popular candidate for
   * almost any input. Subtracting `log p(c)` turns the score into a pointwise
   * mutual information; `log p(c)` is estimated by averaging `log p(c | x')`
   * over a few unrelated inputs, once per candidate set.
   */
  async calibrateCandidates(candidates, nullInputs, { onProgress = null } = {}) {
    if (!nullInputs || nullInputs.length === 0) {
      return new Float64Array(candidates.length);
    }
    const out = new Float64Array(candidates.length);
    for (let i = 0; i < candidates.length; i += 1) {
      let total = 0;
      for (const { sequence, modality } of nullInputs) {
        const { logprob } = await this.score({
          task: TASKS.SEQ2DESC,
          modality,
          description: candidates[i],
          sequence,
        });
        total += logprob;
      }
      out[i] = total / nullInputs.length;
      if (onProgress) onProgress((i + 1) / candidates.length);
    }
    return out;
  }

  /**
   * Zero-shot classification by calibrated likelihood ranking.
   *
   * `calibration` is the per-candidate `log p(c)` from `calibrateCandidates`.
   * Without it the ranking reflects candidate frequency rather than the input,
   * and on this corpus it lands below chance. The reverse direction is added
   * centred: with the modality marker already in the prompt it is nearly
   * constant across candidates, so only its variation can matter.
   */
  async classify({
    sequence,
    candidates,
    modality,
    calibration = null,
    useReverse = true,
    onProgress = null,
  }) {
    const resolved = modality ?? detectModality(sequence) ?? "PROTEIN";
    const forward = [];
    const reverse = [];
    for (let i = 0; i < candidates.length; i += 1) {
      const description = candidates[i];
      forward.push(
        (
          await this.score({
            task: TASKS.SEQ2DESC,
            modality: resolved,
            description,
            sequence,
          })
        ).logprob
      );
      reverse.push(
        useReverse
          ? (
              await this.score({
                task: TASKS.DESC2SEQ,
                modality: resolved,
                description,
                sequence,
              })
            ).logprob
          : 0
      );
      if (onProgress) onProgress((i + 1) / candidates.length);
    }
    const reverseMean = useReverse
      ? reverse.reduce((a, b) => a + b, 0) / reverse.length
      : 0;

    const results = candidates.map((description, i) => ({
      description,
      seq2desc: forward[i],
      desc2seq: reverse[i],
      score:
        forward[i] -
        (calibration ? calibration[i] : 0) +
        (useReverse ? reverse[i] - reverseMean : 0),
    }));
    results.sort((a, b) => b.score - a.score);

    const max = Math.max(...results.map((r) => r.score));
    const weights = results.map((r) => Math.exp(r.score - max));
    const sum = weights.reduce((a, b) => a + b, 0);
    results.forEach((entry, index) => {
      entry.probability = weights[index] / sum;
    });
    return { modality: resolved, results, calibrated: calibration !== null };
  }
}

export { TASKS, detectModality };

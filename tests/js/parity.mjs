/**
 * Cross-implementation parity check for the browser runtime.
 *
 * Runs the *shipped* `web/js` modules under Node against the same ONNX bundle the
 * browser loads, and compares the results with a JSON file of reference values
 * produced by the Python implementation (see `tests/test_js_parity.py`).  Two
 * implementations of the same sampling and scoring rules will drift apart
 * otherwise, and the drift is invisible in a browser.
 *
 * Usage: node tests/js/parity.mjs <bundle-dir> <reference.json>
 */

import { readFile } from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import * as ort from "onnxruntime-web";

import { Runtime, TASKS } from "../../web/js/runtime.js";
import { Tokenizer, detectModality } from "../../web/js/tokenizer.js";

ort.env.wasm.numThreads = 1;
ort.env.logLevel = "error";

const [bundleDir, referencePath] = process.argv.slice(2);
if (!bundleDir || !referencePath) {
  console.error("usage: node parity.mjs <bundle-dir> <reference.json>");
  process.exit(2);
}

/** Minimal `fetch` over the local filesystem. */
function fileFetch(base) {
  return async function fetchImpl(url) {
    const target = path.resolve(base, path.basename(url));
    try {
      const bytes = await readFile(target);
      return {
        ok: true,
        status: 200,
        async json() {
          return JSON.parse(bytes.toString("utf8"));
        },
        async arrayBuffer() {
          return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        },
      };
    } catch (error) {
      return { ok: false, status: 404, async json() { throw error; }, async arrayBuffer() { throw error; } };
    }
  };
}

const reference = JSON.parse(await readFile(referencePath, "utf8"));
const runtime = await Runtime.load({
  ort,
  baseUrl: `${bundleDir}/`,
  fetchImpl: fileFetch(bundleDir),
});

const failures = [];
const report = (name, ok, detail) => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  ${detail}` : ""}`);
  if (!ok) failures.push(name);
};

const close = (a, b, tolerance) => Math.abs(a - b) <= tolerance;

// --- 1. tokenizer ----------------------------------------------------------
const tokenizer = runtime.tokenizer;
report(
  "vocab size",
  tokenizer.vocabSize === reference.vocab_size,
  `js=${tokenizer.vocabSize} py=${reference.vocab_size}`
);

for (const item of reference.prompts) {
  const got = tokenizer.buildPrompt({
    task: item.task,
    modality: item.modality,
    description: item.description ?? undefined,
    sequence: item.sequence ?? undefined,
  });
  report(
    `prompt ${item.task}/${item.modality}`,
    JSON.stringify(got) === JSON.stringify(item.ids),
    `len js=${got.length} py=${item.ids.length}`
  );
}

for (const item of reference.encodings) {
  const got = tokenizer.encode(item.text, item.modality);
  report(
    `encode ${item.modality} ${JSON.stringify(item.text.slice(0, 18))}`,
    JSON.stringify(got) === JSON.stringify(item.ids)
  );
}

for (const item of reference.detect) {
  report(
    `detectModality ${item.sequence.slice(0, 14)}`,
    (detectModality(item.sequence) ?? null) === item.expected,
    `js=${detectModality(item.sequence)} py=${item.expected}`
  );
}

for (const item of reference.alphabet_masks) {
  const mask = tokenizer.allowedIds(item.modality, { allowStop: item.allow_stop });
  report(
    `allowedIds ${item.modality} stop=${item.allow_stop}`,
    JSON.stringify(Array.from(mask)) === JSON.stringify(item.mask)
  );
}

// --- 2. logits -------------------------------------------------------------
for (const item of reference.logits) {
  const { logits } = await runtime._step(item.ids, null, 0);
  let maxDiff = 0;
  for (let i = 0; i < item.last_logits.length; i += 1) {
    maxDiff = Math.max(maxDiff, Math.abs(logits[i] - item.last_logits[i]));
  }
  report(`logits (prefill, ${item.ids.length} tokens)`, maxDiff < 2e-3, `max|d|=${maxDiff.toExponential(2)}`);
}

// --- 3. incremental decoding must match a full prefill ---------------------
{
  const item = reference.logits[0];
  // Prefill the first four tokens, then feed the rest one at a time.  The
  // offset passed with each step is the number of positions already cached,
  // which after a four-token prefill is exactly the index of the token being
  // fed.
  const prefill = 4;
  let { logits, past } = await runtime._step(item.ids.slice(0, prefill), null, 0);
  for (let position = prefill; position < item.ids.length; position += 1) {
    ({ logits, past } = await runtime._step([item.ids[position]], past, position));
  }
  // After feeding every token, the distribution must match the one-shot prefill.
  let maxDiff = 0;
  for (let i = 0; i < item.last_logits.length; i += 1) {
    maxDiff = Math.max(maxDiff, Math.abs(logits[i] - item.last_logits[i]));
  }
  report("incremental == prefill", maxDiff < 2e-3, `max|d|=${maxDiff.toExponential(2)}`);
}

// --- 4. greedy generation --------------------------------------------------
for (const item of reference.greedy) {
  const result = await runtime.generate({
    task: item.task,
    modality: item.modality,
    text: item.text,
    options: {
      greedy: true,
      maxNewTokens: item.max_new_tokens,
      minNewTokens: item.min_new_tokens,
      repetitionPenalty: 1,
      constrainAlphabet: item.constrain,
      topP: 0,
      topK: 0,
    },
  });
  report(
    `greedy ${item.task}/${item.modality}`,
    result.text === item.text_out,
    `js=${JSON.stringify(result.text.slice(0, 40))} py=${JSON.stringify(item.text_out.slice(0, 40))}`
  );
  report(
    `greedy logprob ${item.task}/${item.modality}`,
    close(result.meanLogprob, item.mean_logprob, 2e-3),
    `js=${result.meanLogprob.toFixed(5)} py=${item.mean_logprob.toFixed(5)}`
  );
}

// --- 5. constrained decoding never leaves the alphabet ---------------------
for (const item of reference.constraint_checks) {
  const result = await runtime.generate({
    task: TASKS.DESC2SEQ,
    modality: item.modality,
    text: item.text,
    options: { maxNewTokens: 80, minNewTokens: 60, seed: 7, constrainAlphabet: true },
  });
  const legal = new Set(tokenizer.alphabets[item.modality]);
  const illegal = [...result.text].filter((character) => !legal.has(character));
  report(`constrained output ${item.modality}`, illegal.length === 0, `${illegal.length} illegal`);
}

// --- 6. scoring ------------------------------------------------------------
for (const item of reference.scores) {
  const got = await runtime.score({
    task: item.task,
    modality: item.modality,
    description: item.description,
    sequence: item.sequence,
    lengthNormalise: true,
  });
  report(
    `score ${item.task}/${item.modality}`,
    close(got.logprob, item.logprob, 2e-3),
    `js=${got.logprob.toFixed(5)} py=${item.logprob.toFixed(5)}`
  );
}

// --- 7. candidate calibration ---------------------------------------------
let calibration = null;
if (reference.calibration) {
  calibration = await runtime.calibrateCandidates(
    reference.calibration.candidates,
    reference.calibration.null_inputs.map(([sequence, modality]) => ({ sequence, modality }))
  );
  let maxDiff = 0;
  for (let i = 0; i < calibration.length; i += 1) {
    maxDiff = Math.max(maxDiff, Math.abs(calibration[i] - reference.calibration.logp[i]));
  }
  report("candidate calibration", maxDiff < 2e-3, `max|d|=${maxDiff.toExponential(2)}`);
}

// --- 8. zero-shot classification ranking ----------------------------------
for (const item of reference.classification) {
  const got = await runtime.classify({
    sequence: item.sequence,
    candidates: item.candidates,
    modality: item.modality,
    calibration,
  });
  const ranking = got.results.map((entry) => entry.description);
  report(
    `classify ranking (${item.modality})`,
    JSON.stringify(ranking) === JSON.stringify(item.ranking),
    `top js=${JSON.stringify(ranking[0])} py=${JSON.stringify(item.ranking[0])}`
  );
  const total = got.results.reduce((a, b) => a + b.probability, 0);
  report("classify probabilities sum to one", close(total, 1, 1e-6), `sum=${total}`);
}

console.log(`\n${failures.length === 0 ? "all parity checks passed" : `${failures.length} failed`}`);
process.exit(failures.length === 0 ? 0 : 1);

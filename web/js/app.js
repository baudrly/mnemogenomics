/**
 * UI wiring: controls -> runtime -> 3D views.
 *
 * Everything model-related lives in `runtime.js` and `tokenizer.js` (both
 * headless and unit-tested); this module only moves values between the DOM and
 * those two.
 */

import { Runtime, TASKS, detectModality } from "./runtime.js";
import { BASE_COLOURS, StructureView } from "./structure3d.js";
import { EmbeddingView } from "./embedding3d.js";
import { toFasta } from "./tokenizer.js";

const $ = (id) => document.getElementById(id);
const el = {
  status: $("status-text"),
  badgeParams: $("badge-params"),
  badgePpl: $("badge-ppl"),
  badgeBackend: $("badge-backend"),
  badgeShape: $("badge-shape"),
  mode: $("mode"),
  input: $("input"),
  inputLabel: $("input-label"),
  inputHint: $("input-hint"),
  examples: $("examples"),
  modality: $("modality"),
  modalityField: $("modality-field"),
  candidates: $("candidates"),
  candidatesField: $("candidates-field"),
  run: $("run"),
  progress: $("progress"),
  output: $("output"),
  composition: $("composition"),
  metrics: $("metrics"),
  copy: $("copy"),
  download: $("download"),
  reverse: $("reverse"),
  external: $("external"),
  ranking: $("ranking"),
  classificationPanel: $("classification-panel"),
  structureLegend: $("structure-legend"),
  structureOverlay: $("structure-overlay"),
  toggleRotate: $("toggle-rotate"),
  embeddingPanel: $("embedding-panel"),
  embeddingNote: $("embedding-note"),
  embeddingLegend: $("embedding-legend"),
  embeddingCaption: $("embedding-caption"),
  colourBy: $("colour-by"),
  log: $("log"),
  tooltip: $("tooltip"),
};

const state = {
  runtime: null,
  structure: null,
  embedding: null,
  mode: "desc2seq",
  busy: false,
  last: null,
  calibration: null,
  calibrationKey: null,
};

const DEFAULT_CANDIDATES = [
  "protein; organism homo sapiens",
  "transfer rna charged with ala anticodon agc; trna",
  "long noncoding rna; lncrna",
  "small nuclear rna; snrna",
  "micro rna; mirna",
  "protein coding; gene; organism saccharomyces cerevisiae",
];

// ------------------------------------------------------------------ logging

function log(message, kind = "") {
  const line = document.createElement("p");
  if (kind) line.className = kind;
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  line.append(time, document.createTextNode(message));
  el.log.prepend(line);
  while (el.log.children.length > 80) el.log.lastChild.remove();
}

// ------------------------------------------------------------------- slider

function bindSlider(id, format = (v) => v) {
  const input = $(id);
  const output = $(`${id}-out`);
  const sync = () => {
    output.textContent = format(parseFloat(input.value));
  };
  input.addEventListener("input", sync);
  sync();
  return input;
}

const sliders = {
  temperature: bindSlider("temperature", (v) => v.toFixed(2)),
  topP: bindSlider("topP", (v) => v.toFixed(2)),
  repetition: bindSlider("repetition", (v) => v.toFixed(2)),
  maxTokens: bindSlider("maxTokens", (v) => String(v)),
};

// --------------------------------------------------------------------- mode

const MODE_COPY = {
  desc2seq: {
    label: "Functional description",
    hint: "Descriptions follow the corpus grammar: <em>function; biotype; gene X; organism Y</em>.",
    placeholder: "hemoglobin subunit alpha; protein; gene hba1; organism homo sapiens",
    button: "Generate sequence",
  },
  seq2desc: {
    label: "Residue sequence",
    hint: "Paste residues in any case; whitespace and FASTA headers are stripped.",
    placeholder: "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGS",
    button: "Describe sequence",
  },
  classify: {
    label: "Residue sequence",
    hint: "The sequence is ranked against the candidate descriptions below.",
    placeholder: "GGGGGUAUAGCUCAGUUGGUAGAGCGCUGCCUUUGCAAGGCAGAUGUCAGCGGUUCGAGUCC",
    button: "Rank candidates",
  },
};

function setMode(mode) {
  state.mode = mode;
  for (const button of el.mode.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  const copy = MODE_COPY[mode];
  el.inputLabel.textContent = copy.label;
  el.inputHint.innerHTML = copy.hint;
  el.input.placeholder = copy.placeholder;
  el.run.textContent = copy.button;
  el.modalityField.classList.toggle("hidden", mode !== "desc2seq");
  el.candidatesField.classList.toggle("hidden", mode !== "classify");
  el.classificationPanel.classList.toggle("hidden", mode !== "classify");
  renderExamples();
}

el.mode.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (button && !state.busy) setMode(button.dataset.mode);
});

// ----------------------------------------------------------------- examples

function renderExamples() {
  el.examples.textContent = "";
  const manifest = state.runtime?.manifest;
  const wanted = state.mode === "desc2seq" ? TASKS.DESC2SEQ : TASKS.SEQ2DESC;
  const examples = (manifest?.examples ?? []).filter((item) => item.task === wanted);
  for (const item of examples) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.textContent = item.label.replace(/\s*\([^)]*\)\s*$/, "");
    chip.title = item.text;
    chip.addEventListener("click", () => {
      el.input.value = item.text;
      if (item.modality) el.modality.value = item.modality;
    });
    el.examples.append(chip);
  }
}

// ------------------------------------------------------------------ metrics

function renderMetrics(entries) {
  el.metrics.textContent = "";
  for (const [term, value, note] of entries) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    if (note) {
      const small = document.createElement("small");
      small.textContent = ` ${note}`;
      dd.append(small);
    }
    const wrapper = document.createElement("div");
    wrapper.className = "metric";
    wrapper.append(dt, dd);
    el.metrics.append(wrapper);
  }
}

/** Confidence -> colour: red (unlikely) through amber to cyan (confident). */
function confidenceColour(probability) {
  const p = Math.max(0, Math.min(1, probability));
  if (p < 0.5) {
    const t = p / 0.5;
    return `rgba(${Math.round(248 - 3 * t)}, ${Math.round(113 + 45 * t)}, ${Math.round(113 - 102 * t)}, 0.42)`;
  }
  const t = (p - 0.5) / 0.5;
  return `rgba(${Math.round(245 - 135 * t)}, ${Math.round(158 + 73 * t)}, ${Math.round(11 + 244 * t)}, ${0.22 + 0.3 * t})`;
}

function renderTrack(characters, probabilities, { caret = false } = {}) {
  el.output.textContent = "";
  const fragment = document.createDocumentFragment();
  characters.forEach((character, index) => {
    const span = document.createElement("span");
    span.className = "residue";
    span.textContent = character;
    const probability = probabilities[index];
    if (probability !== undefined) {
      span.style.background = confidenceColour(probability);
      span.title = `p = ${probability.toFixed(3)}`;
    }
    fragment.append(span);
  });
  if (caret) {
    const cursor = document.createElement("span");
    cursor.className = "caret";
    cursor.textContent = " ";
    fragment.append(cursor);
  }
  el.output.append(fragment);
  el.output.scrollTop = el.output.scrollHeight;
}

function renderComposition(sequence, modality) {
  el.composition.textContent = "";
  if (!sequence) return;
  const counts = new Map();
  for (const character of sequence) counts.set(character, (counts.get(character) ?? 0) + 1);
  const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const total = sequence.length;
  for (const [character, count] of ordered) {
    const slice = document.createElement("div");
    slice.style.width = `${(count / total) * 100}%`;
    slice.style.background =
      modality === "PROTEIN"
        ? `hsl(${(character.charCodeAt(0) * 37) % 360} 62% 58%)`
        : `#${(BASE_COLOURS[character] ?? BASE_COLOURS.N).toString(16).padStart(6, "0")}`;
    slice.title = `${character}: ${count} (${((count / total) * 100).toFixed(1)}%)`;
    el.composition.append(slice);
  }
}

function renderStructureLegend(modality) {
  el.structureLegend.textContent = "";
  const items =
    modality === "PROTEIN"
      ? [
          ["hydrophilic", "#38bdf8"],
          ["hydrophobic", "#f59e0b"],
          ["thin / dim = low confidence", "#475569"],
        ]
      : Object.entries(BASE_COLOURS)
          .filter(([base]) => (modality === "RNA" ? base !== "T" : base !== "U"))
          .map(([base, colour]) => [base, `#${colour.toString(16).padStart(6, "0")}`]);
  for (const [label, colour] of items) {
    const span = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = colour;
    span.append(swatch, document.createTextNode(label));
    el.structureLegend.append(span);
  }
}

const EXTERNAL_TOOLS = {
  PROTEIN: (sequence) => [
    ["BLASTp", `https://blast.ncbi.nlm.nih.gov/Blast.cgi?PROGRAM=blastp&PAGE_TYPE=BlastSearch&QUERY=${encodeURIComponent(sequence)}`],
    ["InterPro", `https://www.ebi.ac.uk/interpro/search/sequence/?sequence=${encodeURIComponent(sequence)}`],
  ],
  DNA: (sequence) => [
    ["BLASTn", `https://blast.ncbi.nlm.nih.gov/Blast.cgi?PROGRAM=blastn&PAGE_TYPE=BlastSearch&QUERY=${encodeURIComponent(sequence)}`],
  ],
  RNA: (sequence) => [
    ["BLASTn", `https://blast.ncbi.nlm.nih.gov/Blast.cgi?PROGRAM=blastn&PAGE_TYPE=BlastSearch&QUERY=${encodeURIComponent(sequence)}`],
    ["Rfam", "https://rfam.org/search"],
  ],
};

function renderExternal(sequence, modality) {
  el.external.textContent = "";
  if (!sequence || sequence.length < 20 || !EXTERNAL_TOOLS[modality]) return;
  el.external.append(document.createTextNode("check it: "));
  const tools = EXTERNAL_TOOLS[modality](sequence.slice(0, 1000));
  tools.forEach(([name, href], index) => {
    const link = document.createElement("a");
    link.href = href;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = name;
    el.external.append(link);
    if (index < tools.length - 1) el.external.append(document.createTextNode(" · "));
  });
}

// ------------------------------------------------------------------ actions

function readOptions() {
  const seedRaw = $("seed").value.trim();
  return {
    temperature: parseFloat(sliders.temperature.value),
    topP: parseFloat(sliders.topP.value),
    repetitionPenalty: parseFloat(sliders.repetition.value),
    maxNewTokens: parseInt(sliders.maxTokens.value, 10),
    constrainAlphabet: $("constrain").checked,
    greedy: $("greedy").checked,
    seed: seedRaw === "" ? null : Number(seedRaw) >>> 0,
    minNewTokens: 8,
  };
}

function setBusy(busy, message) {
  state.busy = busy;
  el.run.disabled = busy;
  el.progress.classList.toggle("hidden", !busy);
  if (busy) {
    el.run.innerHTML = `<span class="spinner"></span> ${message ?? "working…"}`;
  } else {
    el.run.textContent = MODE_COPY[state.mode].button;
    el.progress.firstElementChild.style.width = "0%";
  }
}

function cleanSequence(text) {
  return text
    .split("\n")
    .filter((line) => !line.startsWith(">"))
    .join("")
    .replace(/\s+/g, "")
    .toUpperCase();
}

async function runGeneration() {
  const runtime = state.runtime;
  const isForward = state.mode === "desc2seq";
  const raw = el.input.value.trim();
  if (!raw) {
    log("nothing to do: the input is empty", "warn");
    return;
  }
  const text = isForward ? raw : cleanSequence(raw);
  const modality = isForward
    ? el.modality.value
    : detectModality(text) ?? "PROTEIN";
  if (!isForward) log(`input read as ${modality}`);

  const options = readOptions();
  setBusy(true, "decoding");
  renderTrack([], [], { caret: true });
  const characters = [];
  const probabilities = [];
  const started = performance.now();

  try {
    const result = await runtime.generate({
      task: isForward ? TASKS.DESC2SEQ : TASKS.SEQ2DESC,
      modality,
      text,
      options,
      onToken: ({ character, probability, index }) => {
        characters.push(character);
        probabilities.push(probability);
        if (index % 3 === 0 || index < 12) {
          renderTrack(characters, probabilities, { caret: true });
          el.progress.firstElementChild.style.width = `${
            (characters.length / options.maxNewTokens) * 100
          }%`;
        }
      },
    });

    renderTrack([...result.text], result.logprobs.map(Math.exp));
    state.last = { ...result, modality, isForward, promptText: text };

    const outputModality = isForward ? modality : "TEXT";
    renderMetrics([
      ["residues", String(result.text.length)],
      ["mean log p", result.meanLogprob.toFixed(3), "nats/token"],
      ["perplexity", result.perplexity.toFixed(2)],
      ["terminated", result.finished ? "yes" : "budget"],
      ["speed", result.tokensPerSecond.toFixed(1), "tok/s"],
      ["prompt", String(result.promptLength), "tokens"],
    ]);

    if (isForward) {
      renderComposition(result.text, modality);
      renderStructureLegend(modality);
      const info = state.structure.show(
        result.text,
        modality,
        result.logprobs.map(Math.exp)
      );
      el.badgeShape.textContent = `${modality} · ${info.rendered} residues${
        info.truncated ? " (truncated)" : ""
      }`;
      renderExternal(result.text, modality);
      el.structureOverlay.textContent = "";
    } else {
      renderComposition("", modality);
      el.external.textContent = "";
      el.badgeShape.textContent = `${modality} input · ${text.length} residues`;
      renderStructureLegend(modality);
      state.structure.show(text, modality, null);
    }

    el.copy.disabled = false;
    el.download.disabled = !isForward;
    el.reverse.disabled = false;
    log(
      `${result.text.length} tokens in ${((performance.now() - started) / 1000).toFixed(2)} s ` +
        `(${result.tokensPerSecond.toFixed(1)} tok/s), mean log p ${result.meanLogprob.toFixed(3)}`,
      "ok"
    );
  } catch (error) {
    console.error(error);
    log(`generation failed: ${error.message}`, "error");
  } finally {
    setBusy(false);
  }
}

async function runClassification() {
  const sequence = cleanSequence(el.input.value);
  if (sequence.length < 8) {
    log("need at least a few residues to classify", "warn");
    return;
  }
  const candidates = el.candidates.value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  if (candidates.length < 2) {
    log("need at least two candidate descriptions", "warn");
    return;
  }
  setBusy(true, "calibrating");
  try {
    // log p(c) for each candidate, estimated against a few unrelated inputs
    // drawn from the bundled examples. Cached per candidate set: without this
    // the ranking reflects how common each phrase is, not the input.
    const key = candidates.join("\u0000");
    if (state.calibrationKey !== key) {
      const nullInputs = (state.runtime.manifest.examples ?? [])
        .filter((item) => item.task === TASKS.SEQ2DESC)
        .map((item) => ({
          sequence: cleanSequence(item.text),
          modality: item.modality ?? "PROTEIN",
        }))
        .filter((item) => item.sequence.length >= 16);
      state.calibration = nullInputs.length
        ? await state.runtime.calibrateCandidates(candidates, nullInputs, {
            onProgress: (fraction) => {
              el.progress.firstElementChild.style.width = `${fraction * 50}%`;
            },
          })
        : null;
      state.calibrationKey = key;
      log(
        state.calibration
          ? `calibrated ${candidates.length} candidates against ${nullInputs.length} null inputs`
          : "no null inputs available: ranking is uncalibrated and will favour common phrases",
        state.calibration ? "" : "warn"
      );
    }
    setBusy(true, "scoring");
    const { modality, results } = await state.runtime.classify({
      sequence,
      candidates,
      calibration: state.calibration,
      onProgress: (fraction) => {
        el.progress.firstElementChild.style.width = `${50 + fraction * 50}%`;
      },
    });
    el.ranking.textContent = "";
    const best = results[0].probability || 1;
    results.forEach((entry, index) => {
      const item = document.createElement("li");
      if (index === 0) item.className = "top";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = `${(entry.probability / best) * 100}%`;
      const label = document.createElement("div");
      label.className = "label";
      label.textContent = entry.description;
      const numbers = document.createElement("div");
      numbers.className = "numbers";
      numbers.innerHTML =
        `<span>p <b>${(entry.probability * 100).toFixed(1)}%</b></span>` +
        `<span>s→d ${entry.seq2desc.toFixed(3)}</span>` +
        `<span>d→s ${entry.desc2seq.toFixed(3)}</span>`;
      item.append(fill, label, numbers);
      el.ranking.append(item);
    });
    renderStructureLegend(modality);
    state.structure.show(sequence, modality, null);
    el.badgeShape.textContent = `${modality} · ${sequence.length} residues`;
    renderMetrics([
      ["candidates", String(candidates.length)],
      ["top label", results[0].description.slice(0, 28)],
      ["confidence", `${(results[0].probability * 100).toFixed(1)}%`],
      [
        "margin",
        results.length > 1 ? (results[0].score - results[1].score).toFixed(3) : "—",
        "nats",
      ],
    ]);
    log(`ranked ${candidates.length} candidates; top: ${results[0].description}`, "ok");
  } catch (error) {
    console.error(error);
    log(`classification failed: ${error.message}`, "error");
  } finally {
    setBusy(false);
  }
}

el.run.addEventListener("click", () => {
  if (state.busy || !state.runtime) return;
  if (state.mode === "classify") runClassification();
  else runGeneration();
});

el.input.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") el.run.click();
});

el.copy.addEventListener("click", async () => {
  if (!state.last) return;
  await navigator.clipboard.writeText(state.last.text);
  log("copied to the clipboard");
});

el.download.addEventListener("click", () => {
  if (!state.last) return;
  const header = `mnemogenomics|${state.last.modality}|mean_logp=${state.last.meanLogprob.toFixed(4)}|${state.last.promptText.slice(0, 90)}`;
  const blob = new Blob([toFasta(header, state.last.text)], { type: "text/plain" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "mnemogenomics.fasta";
  link.click();
  URL.revokeObjectURL(link.href);
});

el.reverse.addEventListener("click", () => {
  if (!state.last) return;
  const { text, isForward, modality } = state.last;
  el.input.value = text;
  if (isForward) {
    setMode("seq2desc");
  } else {
    setMode("desc2seq");
    el.modality.value = modality;
  }
  log("output fed back in the opposite direction");
});

el.toggleRotate.addEventListener("click", () => {
  const next = !state.structure.controls.autoRotate;
  state.structure.setAutoRotate(next);
  el.toggleRotate.textContent = next ? "pause spin" : "resume spin";
});

// -------------------------------------------------------------- embeddings

function renderEmbeddingLegend(view) {
  el.embeddingLegend.textContent = "";
  for (const { label, colour } of view.legend ?? []) {
    const span = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = `#${colour.toString(16).padStart(6, "0")}`;
    span.append(swatch, document.createTextNode(label || "—"));
    el.embeddingLegend.append(span);
  }
}

async function loadEmbeddings(baseUrl) {
  try {
    const response = await fetch(`${baseUrl}embeddings.json`);
    if (!response.ok) throw new Error(`no embedding bundle (${response.status})`);
    const bundle = await response.json();
    const view = new EmbeddingView($("embedding"), {
      onSelect: (record) => {
        el.input.value = record.text;
        setMode(record.labels.modality === "TEXT" ? "desc2seq" : "seq2desc");
        log(`loaded ${record.id} from the representation space`);
        el.input.scrollIntoView({ behavior: "smooth", block: "center" });
      },
    });
    view.onHover = (record) => {
      if (!record) {
        el.tooltip.classList.add("hidden");
        return;
      }
      el.tooltip.classList.remove("hidden");
      el.tooltip.innerHTML =
        `<b>${record.id || "record"}</b><br>${Object.entries(record.labels)
          .filter(([, value]) => value && value !== "unknown")
          .map(([key, value]) => `${key}: ${value}`)
          .join("<br>")}<div class="seq">${record.text.slice(0, 90)}</div>`;
    };
    document.addEventListener("pointermove", (event) => {
      if (el.tooltip.classList.contains("hidden")) return;
      el.tooltip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - 340)}px`;
      el.tooltip.style.top = `${event.clientY + 14}px`;
    });
    view.load(bundle);
    renderEmbeddingLegend(view);
    state.embedding = view;

    const variance = bundle.projection_info?.explained_variance_ratio ?? [];
    const shown = variance.slice(0, 3).reduce((a, b) => a + b, 0);
    const purity = bundle.purity?.modality;
    el.embeddingNote.textContent = `${bundle.n} held-out records`;
    el.embeddingCaption.innerHTML =
      `Pooled final-layer hidden states of ${bundle.n} held-out records, on their first three principal components ` +
      `(<b>${(shown * 100).toFixed(1)}%</b> of the variance). ` +
      (purity
        ? `A record's 10 nearest neighbours share its molecule type <b>${(purity.purity * 100).toFixed(1)}%</b> of the time, against <b>${(purity.purity_null * 100).toFixed(1)}%</b> for shuffled labels. `
        : "") +
      "Hover to identify a record, click to load it.";

    el.colourBy.addEventListener("change", () => {
      view.setLabelKey(el.colourBy.value);
      renderEmbeddingLegend(view);
    });
    log(`representation space: ${bundle.n} records`, "ok");
  } catch (error) {
    el.embeddingPanel.classList.add("hidden");
    log(`representation space unavailable: ${error.message}`, "warn");
  }
}

// ------------------------------------------------------------------- start

async function boot() {
  el.candidates.value = DEFAULT_CANDIDATES.join("\n");
  state.structure = new StructureView($("structure"));
  renderStructureLegend("DNA");
  setMode("desc2seq");

  const ort = window.ort;
  if (!ort) {
    el.status.textContent = "runtime unavailable";
    log("ONNX Runtime Web did not load — check the network tab", "error");
    return;
  }
  ort.env.wasm.numThreads = Math.min(navigator.hardwareConcurrency || 1, 4);
  ort.env.wasm.simd = true;

  const baseUrl = "model/";
  try {
    const runtime = await Runtime.load({
      ort,
      baseUrl,
      onProgress: (stage) => {
        el.status.textContent = `loading ${stage}…`;
        log(`loading ${stage}`);
      },
    });
    state.runtime = runtime;
    const config = runtime.config;
    el.status.textContent = "ready";
    $("badge-status").classList.add("live");
    el.badgeParams.querySelector("b").textContent = `${(config.parameters / 1e6).toFixed(2)}M`;
    el.badgeBackend.querySelector("b").textContent = runtime.usesCache
      ? "cached KV"
      : "stateless";
    const metrics = runtime.manifest.metrics ?? {};
    const perplexity =
      metrics?.evaluation?.perplexity?.desc2seq?.perplexity ??
      metrics?.training?.val_perplexity ??
      metrics?.val_perplexity;
    if (perplexity) {
      el.badgePpl.querySelector("b").textContent = Number(perplexity).toFixed(2);
    } else {
      el.badgePpl.classList.add("hidden");
    }
    el.run.disabled = false;
    el.run.textContent = MODE_COPY[state.mode].button;
    renderExamples();
    log(
      `model ready: ${config.n_layer} layers, width ${config.n_embd}, ` +
        `context ${config.block_size}, vocabulary ${config.vocab_size}`,
      "ok"
    );
    const verification = runtime.manifest.verification ?? {};
    if (verification.precision === "int8") {
      // For a quantised graph the max logit deviation is the wrong summary:
      // it is dominated by tail logits no sampler reaches. Report the
      // agreement of the distribution instead.
      const real = verification.on_real_prompts ?? {};
      el.badgeBackend.querySelector("b").textContent = "cached KV · int8";
      log(
        `int8 weights: next-token arg-max matches the float model on ` +
          `${(real.argmax_agreement * 100).toFixed(1)}% of positions, mean ` +
          `total-variation distance ${Number(real.mean_total_variation).toFixed(4)}`
      );
    } else if (verification.cached_max_abs_diff !== undefined) {
      log(
        `graph verified against PyTorch to ${Number(
          verification.cached_max_abs_diff
        ).toExponential(1)} absolute`
      );
    }
  } catch (error) {
    console.error(error);
    el.status.textContent = "no model bundle";
    // The weights are a build artefact and are not in the repository, so a
    // freshly deployed page reaches here. Say what is missing and how to get
    // it, rather than leaving a dead interface behind a one-line console error.
    const missing = /404|not found|no manifest/i.test(error.message);
    el.run.textContent = missing ? "No model bundle" : "Model failed to load";
    el.run.disabled = true;
    log(
      missing
        ? "no model bundle at model/ — the weights are a build artefact and are " +
            "not committed. Build one with `make web` (or `mnemogenomics export`) " +
            "and serve web/ locally; see the README."
        : `could not load the model: ${error.message}`,
      "error"
    );
    const notice = document.createElement("div");
    notice.className = "callout";
    notice.style.marginTop = "12px";
    notice.innerHTML = missing
      ? "This page is the interface only: the model weights are a build " +
        "artefact and are not committed to the repository. To run it, clone " +
        "the repo, train or download a checkpoint, then " +
        "<code>make web</code> and serve <code>web/</code>. Everything else on " +
        "this page — the 3D views, the controls — works as shown."
      : `The model could not be loaded: ${error.message}`;
    el.run.parentElement.append(notice);
  }

  loadEmbeddings(baseUrl);
}

boot();

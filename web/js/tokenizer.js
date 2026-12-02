/**
 * Character-level, modality-aware tokenizer.
 *
 * A faithful port of `mnemogenomics/tokenizer.py`.  The vocabulary is read from
 * the `tokenizer.json` written next to the model, so the two implementations
 * cannot drift apart in their ids; what is duplicated here is only the stream
 * layout and the alphabet masks.
 *
 * No DOM and no network access, so this module is unit-testable outside a
 * browser.
 */

export const MODALITIES = ["DNA", "RNA", "PROTEIN", "TEXT"];
export const TASKS = { DESC2SEQ: "D2S", SEQ2DESC: "S2D" };

export class Tokenizer {
  /** @param {object} spec parsed `tokenizer.json` */
  constructor(spec) {
    this.vocab = spec.vocab;
    this.stoi = new Map(this.vocab.map((token, index) => [token, index]));
    this.itos = this.vocab;
    this.special = spec.special;
    this.modalityIds = spec.modalities;
    this.taskIds = spec.tasks;
    this.alphabets = spec.alphabets;

    this.padId = this.special.pad;
    this.unkId = this.special.unk;
    this.bosId = this.special.bos;
    this.eosId = this.special.eos;
    this.sepId = this.special.sep;
    this.descId = this.special.desc;

    this.specialIds = new Set([
      this.padId,
      this.unkId,
      this.bosId,
      this.eosId,
      this.sepId,
      this.descId,
      this.special.mask,
      ...Object.values(this.modalityIds),
      ...Object.values(this.taskIds),
    ]);

    // Byte -> id tables, one per case convention: residues are upper-cased,
    // descriptions lower-cased.
    this.upperTable = new Uint8Array(256).fill(this.unkId);
    this.lowerTable = new Uint8Array(256).fill(this.unkId);
    for (const [token, index] of this.stoi) {
      if (token.length !== 1) continue;
      const code = token.charCodeAt(0);
      if (code < 256) {
        this.upperTable[code] = index;
        this.lowerTable[code] = index;
      }
    }
    for (let code = 97; code <= 122; code += 1) {
      const upper = String.fromCharCode(code - 32);
      const lower = String.fromCharCode(code);
      if (this.stoi.has(upper)) this.upperTable[code] = this.stoi.get(upper);
      if (this.stoi.has(lower)) this.lowerTable[code - 32] = this.stoi.get(lower);
    }

    this.alphabetMask = {};
    for (const modality of MODALITIES) {
      const mask = new Uint8Array(this.vocab.length);
      for (const character of this.alphabets[modality]) {
        const id = this.stoi.get(character);
        if (id !== undefined) mask[id] = 1;
      }
      this.alphabetMask[modality] = mask;
    }
  }

  static async load(url, fetchImpl = fetch) {
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`cannot load tokenizer from ${url}: ${response.status}`);
    return new Tokenizer(await response.json());
  }

  get vocabSize() {
    return this.vocab.length;
  }

  /** @returns {number[]} */
  encode(text, modality = "TEXT") {
    const table = modality === "TEXT" ? this.lowerTable : this.upperTable;
    const legal = modality === "TEXT" ? null : this.alphabetMask[modality];
    const fallback = this.stoi.get(modality === "PROTEIN" ? "X" : "N");
    const out = new Array(text.length);
    for (let i = 0; i < text.length; i += 1) {
      const code = text.charCodeAt(i);
      let id = code < 256 ? table[code] : this.unkId;
      if (legal !== null && !legal[id]) id = fallback;
      out[i] = id;
    }
    return out;
  }

  decode(ids, { skipSpecial = false } = {}) {
    let out = "";
    for (const id of ids) {
      if (skipSpecial && this.specialIds.has(id)) continue;
      out += this.itos[id] ?? "[UNK]";
    }
    return out;
  }

  /**
   * Assemble an inference prompt.
   * `[BOS] [TASK] [DESC] <description> [SEP] [MODALITY]`  for D2S, and the
   * mirror image for S2D.
   */
  buildPrompt({ task, modality, description, sequence }) {
    const taskId = this.taskIds[task];
    const modalityId = this.modalityIds[modality];
    if (taskId === undefined) throw new Error(`unknown task ${task}`);
    if (modalityId === undefined) throw new Error(`unknown modality ${modality}`);
    if (task === TASKS.DESC2SEQ) {
      if (description == null) throw new Error("D2S requires a description");
      return [
        this.bosId,
        taskId,
        this.descId,
        ...this.encode(description.toLowerCase(), "TEXT"),
        this.sepId,
        modalityId,
      ];
    }
    if (sequence == null) throw new Error("S2D requires a sequence");
    return [
      this.bosId,
      taskId,
      modalityId,
      ...this.encode(sequence.toUpperCase(), modality),
      this.sepId,
      this.descId,
    ];
  }

  /** Prompt plus target, and the index at which the target begins. */
  buildExample({ task, modality, description, sequence }) {
    const prompt = this.buildPrompt({ task, modality, description, sequence });
    const target =
      task === TASKS.DESC2SEQ
        ? this.encode(sequence.toUpperCase(), modality)
        : this.encode(description.toLowerCase(), "TEXT");
    return { tokens: [...prompt, ...target, this.eosId], targetStart: prompt.length };
  }

  /** Mask over the vocabulary of tokens legal inside a `modality` span. */
  allowedIds(modality, { allowStop = true } = {}) {
    const mask = Uint8Array.from(this.alphabetMask[modality]);
    if (allowStop) {
      mask[this.eosId] = 1;
      mask[this.sepId] = 1;
    }
    return mask;
  }
}

/**
 * Composition-based modality detection, mirroring `data.detect_modality`.
 * Returns null when the composition is genuinely ambiguous.
 */
export function detectModality(sequence) {
  const text = sequence.toUpperCase().replace(/\s+/g, "");
  if (!text) return null;
  const counts = new Map();
  for (const character of text) counts.set(character, (counts.get(character) ?? 0) + 1);
  const n = text.length;
  const at = (character) => counts.get(character) ?? 0;

  // Residues that cannot appear in a nucleic sequence under any IUPAC code.
  // Note that W, R, Y, K, M, S, B, D, H and V are *not* in this set: they are
  // nucleotide ambiguity codes as well as amino acids.
  const proteinOnly = "*EFIJLOPQXZ";
  let proteinEvidence = 0;
  for (const character of proteinOnly) proteinEvidence += at(character);
  if (proteinEvidence / n > 0.02) return "PROTEIN";

  let nucleic = 0;
  for (const character of "ACGTUN") nucleic += at(character);
  if (nucleic / n >= 0.9) {
    if (at("U") > at("T")) return "RNA";
    if (at("T") > 0) return "DNA";
    return n > 40 ? "DNA" : null;
  }

  let protein = 0;
  for (const character of "ACDEFGHIKLMNPQRSTVWYBZXJOU*-") protein += at(character);
  return protein / n >= 0.9 ? "PROTEIN" : null;
}

/** Wrap a sequence as FASTA. */
export function toFasta(header, sequence, width = 60) {
  const lines = [`>${header}`];
  for (let i = 0; i < sequence.length; i += width) lines.push(sequence.slice(i, i + width));
  return `${lines.join("\n")}\n`;
}

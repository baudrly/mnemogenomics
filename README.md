# mnemogenomics

**One character-level language model for biological sequences and the sentences
that describe them.**

Every FASTA record is already a pair: a curator's sentence in the header, the
molecule underneath. This trains a single decoder-only transformer on both
halves in one token stream, in both directions — a description conditions a
sequence, a sequence conditions a description — with an explicit token saying
which molecule is which.

[**Live demo**](https://baudrly.github.io/mnemogenomics) · runs entirely in your
browser on ONNX Runtime Web, with 3D views of the generated molecule and of the
model's representation space. The weights ship with the repo as a 2.9 MB int8
bundle, so the page works with nothing to install.

---

## Why bother

Three capabilities fall out of the *format* rather than from extra machinery:

| | |
|---|---|
| **Decoding cannot leave the alphabet** | The marker opening a span says which alphabet is legal, so every other logit is masked to `-inf`. Validity becomes a property of the decoder. Measuring what the mask removes was the surprise: the trained model places only a fraction of a percent of its probability outside the alphabet, so it almost never needed the guarantee — an untrained one leaves immediately. |
| **Classification needs no head** | Rank candidate descriptions by `log p(c｜x) − log p(c)` and take the arg-max. Nothing is fine-tuned — though at this scale the result is only weakly above chance, and the suite reports it that way. |
| **One likelihood, both directions** | The same score retrieves descriptions for a sequence and sequences for a description. |

…with the honest caveat that at this scale the model is **much better at
describing sequences than at generating them**: against n-gram models fitted on
the same spans it gains +2.4 nats/character on describing a protein and +0.09
on generating one. A uniform-over-alphabet baseline hides that completely,
which is why the evaluation suite computes the n-gram ones.

Two methodological results travel further than the model does. Training the
identical model on a **randomly split** corpus rather than a homology-clustered
one makes the reported validation loss 2.1% better for nothing — small here
because the ablation model is tiny, but systematic and free to avoid. And
likelihood ranking must be calibrated against each candidate's own prior
(`log p(c|x) − log p(c)`): scored raw, the common phrase wins almost every time
and balanced accuracy lands *below* chance. The exact figures
for the shipped model come out of `make eval`, and every figure and quoted
number in this README is generated from the resulting JSON by
`scripts/make_figures.py` and `scripts/make_numbers.py` — never typed.

## What is here

```
mnemogenomics/      the package
  tokenizer.py      fixed 108-entry character vocabulary, modality-aware
  headers.py        parsers for UniProt / Ensembl / tRNAscan / NCBI headers
  data.py           streaming FASTA → homology-aware splits → packed blocks
  model.py          RoPE · RMSNorm · SwiGLU · GQA · block-diagonal attention
  train.py          masked-conditional training loop, DDP-capable
  generate.py       constrained sampling, scoring, zero-shot classification
  evaluate.py       perplexity · classification · retrieval · generation · calibration
  embed.py          pooled representations, PCA projection, k-NN purity
  export.py         ONNX export (stateless and KV-cached) with verification
  cli.py            `mnemogenomics <subcommand>`
web/                the browser demo (ONNX Runtime Web + three.js)
scripts/            figures, numeric macros, the sweep / ablation / surface runs
tests/              Python suite, plus JS parity and 3D-geometry tests
```

## Quick start

```bash
pip install -e ".[all]"

# 1. Build a corpus from any FASTA files you have
mnemogenomics prepare path/to/*.fasta -o data/mixed \
    --block-size 320 --quota PROTEIN=46000 --default-quota 3500

# 2. Train
mnemogenomics train -d data/mixed -o runs/main \
    --set n_layer=6 --set n_embd=192 --set max_iters=4600

# 3. Use it
mnemogenomics generate -m runs/main/ckpt.pt --direction desc2seq \
    --modality PROTEIN --fasta \
    "hemoglobin subunit alpha; protein; gene hba1; organism homo sapiens"

mnemogenomics generate -m runs/main/ckpt.pt --direction seq2desc \
    MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHF

mnemogenomics classify -m runs/main/ckpt.pt \
    GGGGGUAUAGCUCAGUUGGUAGAGCGCUGCCUUUGCAAGGCAGAUGUCAGCGGUUCGAGUCC \
    "transfer rna; trna" "long noncoding rna; lncrna" "protein; organism homo sapiens"

# 4. Measure it
mnemogenomics evaluate -m runs/main/ckpt.pt -d data/mixed -o runs/main/report.json

# 5. Ship it to a browser (2.9 MB int8 bundle)
mnemogenomics export -m runs/main/ckpt.pt -o web/model --precision int8 \
    --report runs/main/report.json
```

`make all` runs the whole pipeline — corpus, training, evaluation, the size
ladder, the leakage ablation, the ONNX bundle and every figure.

### Getting the data

The corpus is built from public bulk downloads; none is redistributed here.

| Source | File |
|---|---|
| UniProtKB/Swiss-Prot | `uniprot_sprot.fasta.gz` |
| Ensembl yeast CDS | `Saccharomyces_cerevisiae.R64-1-1.cds.all.fa.gz` |
| Ensembl human ncRNA | `Homo_sapiens.GRCh38.ncrna.fa.gz` |
| GtRNAdb (tRNAscan-SE) | `*-tRNAs.fa` for any species |

Drop them in `data/raw/` and run `make data`. The builder reads `.gz` directly
and streams, so the full Swiss-Prot download needs no more memory than a small
one.

## The parts worth stealing

**Homology-aware splits** (`data.cluster_records`, `data.split_clusters`).
Records are sketched with MinHash and near-duplicates linked transitively by LSH
banding; whole clusters go to one split, within strata. The k-mer length is
chosen per alphabet — a four-letter alphabet has only 4⁵ distinct 5-mers, so at a
protein-appropriate *k* every nucleic pair collides and the transitive merge
collapses the entire modality into a single cluster. We hit exactly that bug;
`tests/test_clustering.py` now pins the behaviour.

**Stratified reservoir sampling** (`data._StratifiedReservoir`). A per-stratum
counter keeps the *first* N records of a file, and Swiss-Prot's order tracks
accession and therefore organism. Algorithm R draws uniformly in one pass.

**Document-diagonal attention** (`model.GPT._doc_mask`). Examples are packed into
blocks and never split; the document index of each position restricts attention
to within-example positions. `tests/test_model.py` asserts that a packed block's
logits match its examples run alone.

**Masked conditional loss.** Only the target span is scored, so the number you
report is `log p(target | prompt)` and the two directions are comparable.

**A verified ONNX export.** The rotary position offset is an explicit graph
input: read from the cache tensor's shape it is traced as a *constant*, and
every decode step past the traced length then gets the wrong positions — a
failure that shows up only after a dozen tokens. The browser's JavaScript
sampler and scorer are a second implementation of the same rules, so
`tests/test_js_parity.py` runs both against one bundle under Node and compares
prompts, masks, logits, greedy continuations, likelihoods and rankings.

## The demo

```bash
make web                       # or: mnemogenomics export -m runs/main/ckpt.pt \
                               #       -o web/model --precision int8 \
                               #       --report runs/main/report.json \
                               #       --embeddings runs/main/embeddings.json
cd web && python3 -m http.server 8000
```

The committed bundle holds only the key/value-cached graph, dynamically
quantised to int8: 2.9 MB against 20 MB for the two float graphs. On the
bundle's own example prompts the quantised next-token arg-max matches the float
model on **97.4%** of positions, at a mean total-variation distance of
**0.013** — on random token sequences, which are off-distribution and where the
model is least certain, that falls to 91.1% and 0.042. Pass
`--precision fp32` if you want the float graphs instead; `make web PRECISION=fp32`
does the same.

Generate in either direction, watch each residue shaded by the model's
confidence in it, rank candidate labels zero-shot, and rotate the molecule in
3D. The 3D view is a **schematic**: canonical B-form and A-form helix geometry
for nucleic acids, a propensity-driven backbone coloured by hydropathy for
proteins. No fold is being predicted, and the interface says so.

## Tests

```bash
pytest tests -q          # 117 tests: tokenizer, headers, data, clustering,
                         # sampling, model, generation, export, JS parity
node tests/js/geometry.test.mjs
```

## Honestly

The shipped model is ~2.5M parameters trained on ~35M tokens on two CPU cores.
That is three to four orders of magnitude below the models this would have to be
compared against to say anything about capability, and the claims here are about
the formulation instead. No generated sequence has been folded, expressed or
searched against a structure database; the composition statistics the
evaluation suite reports are the only evidence offered, and they are weak
evidence. Descriptions are
template-like database prose, not free text. Sequences are windowed to 200
residues. Swiss-Prot's bias toward well-studied organisms is inherited by the
held-out splits.

## Figures and reported numbers

`make figures` regenerates all fourteen figures from the run artefacts, plus a
file of LaTeX macros holding every measured quantity. Both read the same JSON
the evaluation suite writes, so a figure or a number cannot drift from the run
it describes. A missing artefact produces a visible `??` rather than a
plausible-looking value.

## Credits and licence

The training loop's shape is inherited from
[nanoGPT](https://github.com/karpathy/nanoGPT); the architecture, data pipeline,
evaluation and deployment are not. MIT licensed.

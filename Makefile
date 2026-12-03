# mnemogenomics -- end-to-end reproduction.
#
#   make data      build the packed corpus from the FASTA sources in RAW
#   make train     train the main model
#   make eval      evaluation suite, embeddings, decoding surface
#   make sweep     the size ladder and the leakage ablation
#   make web       export the ONNX bundle into the demo
#   make figures   regenerate every figure and numeric macro from the artefacts
#   make test      the Python and JavaScript test suites
#   make all       the lot, in order

PY      ?= python3
RAW     ?= data/raw
DATA    ?= data/mixed
RUN     ?= runs/main
CKPT    := $(RUN)/ckpt.pt
REPORT  := $(RUN)/report.json
FASTA   := $(wildcard $(RAW)/*.fa $(RAW)/*.fasta $(RAW)/*.fa.gz $(RAW)/*.fasta.gz)

.PHONY: all data train eval sweep web figures test clean distclean

all: data train eval sweep web figures

data: $(DATA)/manifest.json

$(DATA)/manifest.json:
	@test -n "$(FASTA)" || { echo "no FASTA files in $(RAW) -- see README"; exit 1; }
	$(PY) -m mnemogenomics.cli -v prepare $(FASTA) -o $(DATA) \
	  --block-size 320 --max-sequence-chars 200 --max-description-chars 140 \
	  --val-fraction 0.03 --test-fraction 0.03 \
	  --quota PROTEIN=46000 --quota DNA=10000 --default-quota 3500

train: $(CKPT)

$(CKPT): $(DATA)/manifest.json
	$(PY) -m mnemogenomics.cli -v train -d $(DATA) -o $(RUN) \
	  --set n_layer=6 --set n_embd=192 --set n_head=6 --set n_kv_head=3 \
	  --set batch_size=12 --set gradient_accumulation_steps=2 \
	  --set learning_rate=1.5e-3 --set warmup_iters=300 \
	  --set max_iters=4600 --set lr_decay_iters=4600 --set min_lr_ratio=0.08 \
	  --set eval_interval=200 --set eval_iters=24 --set log_interval=50

eval: $(REPORT) $(RUN)/embeddings.json $(RUN)/surface.json

$(REPORT): $(CKPT)
	$(PY) -m mnemogenomics.cli -v evaluate -m $(CKPT) -d $(DATA) -o $@

$(RUN)/embeddings.json: $(CKPT)
	$(PY) -m mnemogenomics.cli -v embed -m $(CKPT) -d $(DATA) -o $@ --limit 600

$(RUN)/surface.json: $(CKPT)
	$(PY) scripts/experiments.py surface -m $(CKPT) --data $(DATA) -o $@

sweep: runs/sweep.json runs/ablation.json

runs/sweep.json: $(DATA)/manifest.json
	$(PY) scripts/experiments.py sweep --data $(DATA) --runs runs

runs/ablation.json:
	$(PY) scripts/experiments.py leakage $(FASTA) --runs runs

web: web/model/manifest.json

# int8 by default: the committed bundle is what the demo loads, and a 2.9 MB
# download beats a 20 MB one for a page people open out of curiosity.
PRECISION ?= int8

web/model/manifest.json: $(CKPT) $(REPORT) $(RUN)/embeddings.json
	$(PY) -m mnemogenomics.cli -v export -m $(CKPT) -o web/model \
	  --precision $(PRECISION) \
	  --report $(REPORT) --embeddings $(RUN)/embeddings.json

# Figures and the numeric macros are generated straight from the run
# artefacts, so a figure can never disagree with the run it describes.
FIGS ?= build/figures

figures:
	$(PY) scripts/make_figures.py --runs runs --data $(DATA) --out $(FIGS)
	$(PY) scripts/make_figures.py --runs runs --data $(DATA) \
	  --out $(FIGS)/dark --theme dark
	$(PY) scripts/make_numbers.py --runs runs --data $(DATA) \
	  --out build/numbers.tex

test:
	$(PY) -m pytest tests -q
	node tests/js/geometry.test.mjs

clean:
	rm -rf build **/__pycache__ .pytest_cache

distclean: clean
	rm -rf $(DATA) runs web/model

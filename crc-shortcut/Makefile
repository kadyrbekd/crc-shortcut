.PHONY: help install smoke data train-all eval-all colour search report figures bench verify clean all
.DEFAULT_GOAL := help

PY      ?= python3
SEEDS   ?= 0 1 2
MODELS  ?= resnet18 vit_small

help:
	@echo "CRC-Shortcut -- two cohorts, one CNN, one Transformer"
	@echo ""
	@echo "  make install     install Python dependencies"
	@echo "  make smoke       synthetic end-to-end run (< 2 min, no download)"
	@echo "  make data        download + extract both cohorts (several GB)"
	@echo "  make search      budget-matched Optuna search for both models"
	@echo "  make train-all   train both models on cohort A, all seeds"
	@echo "  make eval-all    evaluate: external cohort, cross-dataset, ablations"
	@echo "  make colour      fit the colour-only shortcut floor"
	@echo "  make bench       measured efficiency benchmark (no data needed)"
	@echo "  make report      build tables from results/"
	@echo "  make figures     draw every figure from run outputs, with provenance"
	@echo "  make verify      re-hash every figure's sources and report drift"
	@echo "  make all         data -> train -> eval -> colour -> report"
	@echo "  make clean       remove runs/ and results/"

install:
	$(PY) -m pip install -r requirements.txt

# ---------------------------------------------------------------- smoke
smoke:
	$(PY) -m src.make_synthetic --n-per-class 24 --size 64
	$(PY) -m src.train    --config configs/smoke.yaml
	$(PY) -m src.evaluate --config configs/smoke.yaml
	$(PY) -m src.colour_control --config configs/smoke_colour.yaml
	$(PY) -m src.report
	$(PY) -m src.figures
	$(PY) -m src.provenance --verify
	@echo ""
	@echo "Smoke test passed. The numbers are meaningless (synthetic data);"
	@echo "what it proves is that every stage runs."

# ---------------------------------------------------------------- real data
data:
	$(PY) -m src.download

search:
	@for m in $(MODELS); do \
		echo "=== search $$m (identical budget) ==="; \
		$(PY) -m src.search --config configs/$${m}_nct.yaml --trials 15 --epochs 8; \
	done

train-all:
	@for m in $(MODELS); do \
		for s in $(SEEDS); do \
			echo "=== train $$m seed $$s ==="; \
			$(PY) -m src.train --config configs/$${m}_nct.yaml \
				--seed $$s --out-dir runs/$${m}_nct_seed$$s; \
		done; \
	done

eval-all:
	@for m in $(MODELS); do \
		for s in $(SEEDS); do \
			echo "=== eval $$m seed $$s ==="; \
			$(PY) -m src.evaluate --config configs/$${m}_nct.yaml \
				--checkpoint runs/$${m}_nct_seed$$s/best.pt \
				--out-json results/$${m}_nct_seed$$s.json; \
		done; \
	done

colour:
	$(PY) -m src.colour_control --config configs/colour_control.yaml

report:
	$(PY) -m src.report

# Measured on whatever machine runs it; needs no dataset.
bench:
	$(PY) -m src.benchmark --out results/benchmark.json

# Draws ONLY from run outputs. A figure whose source JSON is absent is skipped,
# never drawn from assumed values.
figures:
	$(PY) -m src.figures

# Re-hashes every source recorded in the figure manifest.
verify:
	$(PY) -m src.provenance --verify

all: data train-all eval-all colour report bench figures verify

clean:
	rm -rf runs results data/synthetic
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

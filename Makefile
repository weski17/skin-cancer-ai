# Common tasks. `make help` shows an overview.

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,$(shell command -v python >/dev/null 2>&1 && echo python || echo python3))

.PHONY: help setup data npy validate train leakage summary check clean

help:       ## Show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:      ## Install packages and the project
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

data:       ## Balance and augment the dataset (overwrites the CSV lists)
	$(PYTHON) scripts/augment_dataset.py

npy:        ## Split and save as .npy
	$(PYTHON) scripts/prepare_npy.py

validate:   ## Check the dataset (expected values of dataset version 1)
	$(PYTHON) scripts/validate_dataset.py

train:      ## Train the variants in MODEL_DICT -> runs/
	$(PYTHON) scripts/train.py

leakage:    ## Training/test overlap -> results/leakage.md
	$(PYTHON) scripts/check_leakage.py

summary:    ## Summarize all runs -> results/summary.md
	$(PYTHON) scripts/summarize_results.py

check:      ## Syntax check of all Python files
	$(PYTHON) -m compileall -q src scripts

clean:      ## Remove Python caches
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

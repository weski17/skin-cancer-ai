# Häufige Aufgaben. `make help` zeigt eine Übersicht.

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,$(shell command -v python >/dev/null 2>&1 && echo python || echo python3))

.PHONY: help setup data npy validate train leakage summary check clean

help:       ## Diese Hilfe
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

setup:      ## Pakete und Projekt installieren
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

data:       ## Datensatz balancieren und augmentieren (überschreibt die CSV-Listen)
	$(PYTHON) scripts/augment_dataset.py

npy:        ## Aufteilen und als .npy speichern
	$(PYTHON) scripts/prepare_npy.py

validate:   ## Datensatz prüfen (Sollwerte von Datensatzversion 1)
	$(PYTHON) scripts/validate_dataset.py

train:      ## Varianten aus MODEL_DICT trainieren -> runs/
	$(PYTHON) scripts/train.py

leakage:    ## Überschneidung Training/Test -> results/leakage.md
	$(PYTHON) scripts/check_leakage.py

summary:    ## Alle Läufe zusammenfassen -> results/summary.md
	$(PYTHON) scripts/summarize_results.py

check:      ## Syntaxprüfung aller Python-Dateien
	$(PYTHON) -m compileall -q src scripts

clean:      ## Python-Caches entfernen
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

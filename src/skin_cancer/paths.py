"""Zentrale Pfaddefinitionen.

Alle Skripte lösen Dateien relativ zum Repository auf statt relativ zum aktuellen
Arbeitsverzeichnis. Liegen Daten oder Läufe woanders, lassen sie sich über
Umgebungsvariablen umleiten.
"""

import os
from pathlib import Path

#: Wurzel des Repositorys (``src/skin_cancer/paths.py`` -> drei Ebenen nach oben).
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Datenordner (``SKIN_CANCER_DATA_DIR``): ``processed/``, ``balanced_4081_augmented/``, ``model_data/``.
DATA_DIR = Path(os.environ.get("SKIN_CANCER_DATA_DIR", REPO_ROOT / "data"))

#: Von ``scripts/prepare_npy.py`` erzeugte ``.npy``-Dateien (nicht versioniert).
NPY_DIR = DATA_DIR / "model_data" / "npy_files"

#: Neue Trainingsläufe (``SKIN_CANCER_RUNS_DIR``), von git ignoriert.
RUNS_DIR = Path(os.environ.get("SKIN_CANCER_RUNS_DIR", REPO_ROOT / "runs"))

#: Versionierte Ergebnisse der abgeschlossenen Läufe.
RESULTS_DIR = REPO_ROOT / "results"

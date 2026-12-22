"""Central path definitions.

All scripts resolve files relative to the repository instead of the current working
directory. If data or runs are located elsewhere, they can be redirected through
environment variables.
"""

import os
from pathlib import Path

#: Repository root (``src/skin_cancer/paths.py`` -> three levels up).
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Data folder (``SKIN_CANCER_DATA_DIR``), containing ``processed/``,
#: ``balanced_4081_augmented/`` and ``model_data/``.
DATA_DIR = Path(os.environ.get("SKIN_CANCER_DATA_DIR", REPO_ROOT / "data"))

#: ``.npy`` files produced by ``scripts/prepare_npy.py`` (not versioned).
NPY_DIR = DATA_DIR / "model_data" / "npy_files"

#: New training runs (``SKIN_CANCER_RUNS_DIR``), ignored by git.
RUNS_DIR = Path(os.environ.get("SKIN_CANCER_RUNS_DIR", REPO_ROOT / "runs"))

#: Versioned results of the completed runs.
RESULTS_DIR = REPO_ROOT / "results"

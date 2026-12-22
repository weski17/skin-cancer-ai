"""Trainiert alle Varianten aus ``skin_cancer.models.MODEL_DICT``.

Aufruf (aus beliebigem Verzeichnis)::

    python scripts/train.py

Voraussetzung sind die ``.npy``-Dateien aus ``scripts/prepare_npy.py``.
Die Ergebnisse landen in ``runs/<variante>/``.
"""

import _bootstrap  # noqa: F401

from skin_cancer.train import main

if __name__ == "__main__":
    main()

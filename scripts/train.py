"""Trains all variants in ``skin_cancer.models.MODEL_DICT``.

Usage (from any directory)::

    python scripts/train.py

Requires the ``.npy`` files produced by ``scripts/prepare_npy.py``.
The results are written to ``runs/<variant>/``.
"""

import _bootstrap  # noqa: F401

from skin_cancer.train import main

if __name__ == "__main__":
    main()

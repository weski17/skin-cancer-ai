"""Redraws training history and confusion matrix of saved runs from their result files.

No TensorFlow and no images are needed. The history comes from ``model_results.json``. The
confusion matrix counts come from the same file (runs trained with the current code) or from
``confusion_matrix.json`` next to it; without them the matrix is left as it is.

Usage: ``python3 scripts/plot_results.py results/experiments/<run> [...] [--language de]``
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are only saved

import numpy as np

import _bootstrap  # noqa: F401
from skin_cancer.plotting import CONFUSION_LABELS, plot_confusion_matrix, plot_training_history


def load_confusion_matrix(run: Path, metrics: dict):
    """Stored counts of a run, checked against its per-class metrics, or ``None``."""
    counts = metrics.get("confusion_matrix")
    sidecar = run / "confusion_matrix.json"
    if counts is None and sidecar.is_file():
        counts = json.loads(sidecar.read_text(encoding="utf-8"))["counts"]
    if counts is None:
        return None
    matrix = np.array(counts)
    support = matrix.sum(axis=1)
    if not (np.array_equal(support, metrics["support"])
            and np.allclose(np.diag(matrix) / support, metrics["recall"])):
        raise ValueError(f"{run}: confusion matrix does not match the per-class metrics")
    return matrix


def main() -> None:
    """Redraws the figures of every run folder given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders with model_results.json")
    parser.add_argument("--language", choices=sorted(CONFUSION_LABELS), default="en",
                        help="labels of the confusion matrix")
    args = parser.parse_args()

    for run in args.runs:
        data = json.loads((run / "model_results.json").read_text(encoding="utf-8"))
        viz = run / "viz"
        viz.mkdir(exist_ok=True)
        plot_training_history(data["history"], viz / "training_history.png")
        print(f"saved {viz / 'training_history.png'}")

        metrics = data["class_metrics"]
        matrix = load_confusion_matrix(run, metrics)
        if matrix is None:
            print(f"{run.name}: no confusion matrix counts stored, figure unchanged")
            continue
        plot_confusion_matrix(matrix, metrics["classes"], viz / "confusion_matrix.png",
                              data["name"], language=args.language)
        print(f"saved {viz / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()

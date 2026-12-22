"""Figures of a run in one house style: cream background, dark olive and brass.

No TensorFlow import, so saved runs can be redrawn with ``scripts/plot_results.py``.

The fonts (Cormorant Garamond for titles, DM Sans for labels) are not part of the repository.
They are used if they are installed or if their TTF files are in ``fonts/`` (or in the folder
named by ``SKIN_CANCER_FONT_DIR``); otherwise matplotlib's DejaVu fonts are used.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from skin_cancer.paths import REPO_ROOT

CREAM = "#f6f3e9"
INK = "#29352a"
MUTED = "#586457"
DARK_OLIVE = "#293c2d"
OLIVE = "#758261"
BRASS = "#B8963E"
GRID = "#dcd8c8"

#: Sequential ramp for counts: the lightness falls steadily from cream to dark olive.
HEATMAP = LinearSegmentedColormap.from_list("cream_olive", [CREAM, "#c3c6a8", OLIVE, DARK_OLIVE])

#: The two splits differ in lightness, line style and marker, not in hue alone.
TRAINING = {"color": DARK_OLIVE, "linestyle": "-", "marker": "o"}
VALIDATION = {"color": BRASS, "linestyle": "--", "marker": "D"}

CONFUSION_LABELS = {
    "en": ("Confusion matrix", "Predicted class", "True class"),
    "de": ("Konfusionsmatrix", "Vorhergesagte Klasse", "Wahre Klasse"),
}


def _font(files: tuple, family: str, fallback: str) -> str:
    """Family name of a house font if it is available, else ``fallback``."""
    folder = Path(os.environ.get("SKIN_CANCER_FONT_DIR", REPO_ROOT / "fonts"))
    for name in files:
        path = folder / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            return font_manager.FontProperties(fname=str(path)).get_name()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return family if family in installed else fallback


def _style() -> dict:
    """Matplotlib settings shared by all figures."""
    return {
        "font.family": _font(("sans.ttf", "DMSans-Regular.ttf"), "DM Sans", "DejaVu Sans"),
        "font.size": 14,
        "figure.facecolor": CREAM,
        "figure.constrained_layout.h_pad": 0.12,
        "figure.constrained_layout.w_pad": 0.12,
        "savefig.facecolor": CREAM,
        "axes.facecolor": CREAM,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "legend.frameon": False,
        "hatch.color": CREAM,
    }


def _title_font(size: int) -> dict:
    """Keyword arguments for a title in the serif font."""
    family = _font(("editorial.ttf", "CormorantGaramond-Regular.ttf"), "Cormorant Garamond",
                   "DejaVu Serif")
    return {"fontfamily": family, "fontsize": size, "color": DARK_OLIVE}


def _save(fig, out_path, dpi: int) -> None:
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_training_history(history: dict, out_path) -> None:
    """Accuracy and loss per epoch for training and validation (``history`` of a Keras run)."""
    with plt.rc_context(_style()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
        for ax, key, label in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
            for prefix, name, look in (("", "Training", TRAINING), ("val_", "Validation", VALIDATION)):
                ax.plot(history[prefix + key], label=name, linewidth=2.2, markersize=5, **look)
            ax.set_title(f"Model {label}", **_title_font(24))
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.grid(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, handlelength=3.2)
        _save(fig, out_path, dpi=150)


def plot_confusion_matrix(matrix, class_names, out_path, model_name: str,
                          language: str = "en") -> None:
    """Counts of true (rows) against predicted (columns) classes."""
    matrix = np.asarray(matrix)
    title, predicted, true = CONFUSION_LABELS[language]
    ticks = np.arange(len(class_names))
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
        # The cream cell edges separate neighbouring cells.
        image = ax.pcolormesh(matrix, cmap=HEATMAP, vmin=0, edgecolors=CREAM, linewidth=2)
        for (row, column), count in np.ndenumerate(matrix):
            ax.text(column + 0.5, row + 0.5, f"{count:d}", ha="center", va="center", fontsize=15,
                    color=CREAM if count > 0.5 * matrix.max() else INK)
        ax.set_xticks(ticks + 0.5, class_names)
        ax.set_yticks(ticks + 0.5, class_names)
        ax.set_aspect("equal")
        ax.invert_yaxis()  # first class at the top
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(predicted, labelpad=10)
        ax.set_ylabel(true, labelpad=10)
        ax.set_title(model_name, fontsize=12, color=MUTED, pad=10)
        fig.suptitle(title, **_title_font(28))
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        bar.outline.set_visible(False)
        _save(fig, out_path, dpi=200)


def plot_class_metrics(class_names, precision, recall, f1, out_path, model_name: str) -> None:
    """Precision, recall and F1 score per class as grouped bars."""
    x = np.arange(len(class_names))
    width = 0.26
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(14, 8), layout="constrained")
        series = (("Precision", precision, DARK_OLIVE, None), ("Recall", recall, OLIVE, "//"),
                  ("F1-Score", f1, BRASS, ".."))
        for offset, (label, values, color, hatch) in zip((-width, 0, width), series):
            ax.bar(x + offset, values, width - 0.02, label=label, color=color, hatch=hatch,
                   linewidth=0)
        ax.set_xlabel("Skin lesion class")
        ax.set_ylabel("Score")
        ax.set_xticks(x, class_names)
        ax.grid(True, axis="y")
        ax.set_title(model_name, fontsize=12, color=MUTED, pad=10)
        fig.suptitle("Per-class metrics", **_title_font(28))
        fig.legend(loc="outside lower center", ncols=3)
        _save(fig, out_path, dpi=200)


def plot_class_distribution(class_names, support, out_path, model_name: str) -> None:
    """Number of test images per class."""
    with plt.rc_context(_style()):
        fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
        ax.bar(class_names, support, width=0.7, color=OLIVE)
        ax.set_xlabel("Skin lesion class")
        ax.set_ylabel("Number of test images")
        ax.grid(True, axis="y")
        ax.set_title(model_name, fontsize=12, color=MUTED, pad=10)
        fig.suptitle("Test data distribution", **_title_font(28))
        _save(fig, out_path, dpi=200)

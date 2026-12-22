"""Summarizes all ``results/experiments/*/model_results.json`` files in one report.

The test accuracy comes from the checkpoint with the highest ``val_accuracy``. Runs with a
different test set size use different dataset versions and are listed in separate tables.

Usage: ``python3 scripts/summarize_results.py`` (writes ``results/summary.md``)
"""

import json

import _bootstrap  # noqa: F401
from skin_cancer.paths import RESULTS_DIR

#: Dataset versions, recognizable by the number of test images.
VERSIONS = {
    4288: "version 2 (mel, nv, bkl 4,881 images each, other classes 4,081)",
    4291: "version 1 (4,081 images per class)",
}


def percent(value: float) -> str:
    """Share as a percentage with two decimal places."""
    return f"{100 * value:.2f}%"


def load_runs() -> list[dict]:
    """Reads all result files and extracts the key figures."""
    runs = []
    for path in sorted((RESULTS_DIR / "experiments").glob("*/model_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        runs.append({
            "name": path.parent.name,
            "test_accuracy": data["test"]["accuracy"],
            "macro_f1": data["class_metrics"]["detailed_report"]["macro avg"]["f1-score"],
            "val_accuracy": data["training"]["best_val_accuracy"],
            "epochs": data["training"]["epochs_trained"],
            "parameters": data["parameters"]["total"],
            "test_size": int(sum(data["class_metrics"]["support"])),
        })
    return runs


def to_markdown(runs: list[dict]) -> str:
    """One table per dataset version, sorted by test accuracy in descending order."""
    lines = [
        "# Results overview",
        "",
        "Generated with `python3 scripts/summarize_results.py`. One run per variant.",
    ]
    for size, title in VERSIONS.items():
        selected = sorted((r for r in runs if r["test_size"] == size),
                          key=lambda r: -r["test_accuracy"])
        lines += [
            "",
            f"## Dataset {title}, {size:,} test images",
            "",
            "| Folder | Test accuracy | Macro F1 | Best val accuracy | Epochs | Parameters |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for r in selected:
            params = f"{r['parameters']:,}"
            lines.append(
                f"| [`{r['name']}`](experiments/{r['name']}/model_results.json) "
                f"| {percent(r['test_accuracy'])} | {percent(r['macro_f1'])} "
                f"| {percent(r['val_accuracy'])} | {r['epochs']} | {params} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Writes ``results/summary.md`` and prints the report."""
    report = to_markdown(load_runs())
    (RESULTS_DIR / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

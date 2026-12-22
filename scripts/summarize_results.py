"""Fasst alle ``results/experiments/*/model_results.json`` in einer Tabelle zusammen.

Die Test-Accuracy stammt aus dem Checkpoint mit der höchsten ``val_accuracy``. Läufe mit
unterschiedlicher Testgröße benutzen unterschiedliche Datensatzversionen und stehen in
getrennten Tabellen.

Aufruf: ``python3 scripts/summarize_results.py`` (schreibt ``results/summary.md``)
"""

import json

import _bootstrap  # noqa: F401

from skin_cancer.paths import RESULTS_DIR

#: Datensatzversionen, erkennbar an der Anzahl der Testbilder.
VERSIONS = {
    4288: "Version 2 (mel, nv, bkl je 4881 Bilder, übrige Klassen 4081)",
    4291: "Version 1 (4081 Bilder je Klasse)",
}


def percent(value):
    """Anteil als Prozentzahl mit zwei Nachkommastellen und Dezimalkomma."""
    return f"{100 * value:.2f}".replace(".", ",") + " %"


def load_runs():
    """Liest alle Ergebnisdateien und zieht die Kennzahlen heraus."""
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


def to_markdown(runs):
    """Eine Tabelle je Datensatzversion, absteigend nach Test-Accuracy."""
    lines = ["# Ergebnisübersicht", "", "Erzeugt mit `python3 scripts/summarize_results.py`. Je Variante ein Lauf."]
    for size, title in VERSIONS.items():
        selected = sorted((r for r in runs if r["test_size"] == size), key=lambda r: -r["test_accuracy"])
        lines += [
            "",
            f"## Datensatz {title}, {size} Testbilder",
            "",
            "| Ordner | Test-Accuracy | Macro-F1 | beste Val-Accuracy | Epochen | Parameter |",
            "|:--|--:|--:|--:|--:|--:|",
        ]
        for r in selected:
            params = f"{r['parameters']:,}".replace(",", ".")
            lines.append(
                f"| [`{r['name']}`](experiments/{r['name']}/model_results.json) "
                f"| {percent(r['test_accuracy'])} | {percent(r['macro_f1'])} "
                f"| {percent(r['val_accuracy'])} | {r['epochs']} | {params} |"
            )
    return "\n".join(lines) + "\n"


def main():
    """Schreibt ``results/summary.md`` und gibt die Tabelle aus."""
    report = to_markdown(load_runs())
    (RESULTS_DIR / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

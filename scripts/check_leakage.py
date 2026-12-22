"""Misst, wie stark sich Trainings- und Testdaten überschneiden.

Das Skript rekonstruiert die Aufteilung von ``prepare_npy.py`` allein aus den versionierten
CSV-Dateien (Bildnamen und HAM10000-Metadaten). Bilder, TensorFlow und OpenCV werden nicht
benötigt. Gezählt wird, wie viele Testbilder

* eine augmentierte Kopie sind,
* aus demselben Originalbild stammen wie ein Trainingsbild,
* dieselbe Läsion (``lesion_id``) zeigen wie ein Trainingsbild.

Aufruf: ``python3 scripts/check_leakage.py`` (schreibt ``results/leakage.md``)
"""

import csv
import random

import _bootstrap  # noqa: F401

from skin_cancer.paths import DATA_DIR, RESULTS_DIR

# Muss mit scripts/prepare_npy.py übereinstimmen.
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
EXTENDED = {"mel", "nv", "bkl"}
RANDOM_SEED = 42


def read_rows(path):
    """Liest eine CSV-Datei als Liste von Dictionaries."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def source_id(image_name):
    """``ISIC_0027419_aug_1234_5.jpg`` -> ``ISIC_0027419`` (Originalbild)."""
    return "_".join(image_name.rsplit(".", 1)[0].split("_")[:2])


def split_class(class_name):
    """Teilt die Bildnamen einer Klasse genau wie ``prepare_npy.py``.

    :return: ``(train, val, test)`` als Listen von Dateinamen
    """
    rows = read_rows(DATA_DIR / "balanced_4081_augmented" / f"{class_name}_labels.csv")
    names = [row["image_name"] for row in rows]
    random.seed(RANDOM_SEED + CLASSES.index(class_name))
    random.shuffle(names)

    if class_name in EXTENDED:
        train, val, test = 3657, 612, 612
    else:
        total = 4081
        train, val = int(total * 0.7), int(total * 0.15)
        test = total - train - val
    return names[:train], names[train:train + val], names[train + val:train + val + test]


def analyse():
    """Zählt die Überschneidungen je Klasse."""
    lesion_of = {
        row["image_id"]: row["lesion_id"]
        for row in read_rows(DATA_DIR / "processed" / "HAM10000_metadata.csv")
    }
    results = []
    for class_name in CLASSES:
        train, val, test = split_class(class_name)
        train_sources = {source_id(n) for n in train}
        train_lesions = {lesion_of[s] for s in train_sources}
        results.append({
            "class": class_name,
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "augmented": sum("_aug_" in n or "_fix_" in n or "_final_" in n for n in test),
            "same_image": sum(source_id(n) in train_sources for n in test),
            "same_lesion": sum(lesion_of[source_id(n)] in train_lesions for n in test),
        })
    return results


def percent(part, whole):
    """Anteil als Prozentzahl mit einer Nachkommastelle und Dezimalkomma."""
    return f"{100 * part / whole:.1f}".replace(".", ",") + " %"


def to_markdown(results):
    """Formatiert das Ergebnis als Markdown-Tabelle mit Summenzeile."""
    total = {key: sum(r[key] for r in results) for key in results[0] if key != "class"}
    lines = [
        "# Überschneidung zwischen Training und Test",
        "",
        "Erzeugt mit `python3 scripts/check_leakage.py` aus den versionierten CSV-Dateien.",
        "",
        "| Klasse | Train | Val | Test | Test: augmentierte Kopie | Test: Original auch im Training "
        "| Test: Läsion auch im Training |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for row in results + [{"class": "**gesamt**", **total}]:
        lines.append(
            f"| {row['class']} | {row['train']} | {row['val']} | {row['test']} | {row['augmented']} "
            f"| {row['same_image']} | {row['same_lesion']} |"
        )
    lines += [
        "",
        f"- **{percent(total['same_image'], total['test'])}** der Testbilder stammen aus einem "
        "Originalbild, das (ggf. augmentiert) auch im Training liegt.",
        f"- **{percent(total['same_lesion'], total['test'])}** zeigen eine Läsion, die auch im "
        "Training vorkommt.",
        f"- Nur **{total['test'] - total['same_lesion']}** von {total['test']} Testbildern haben keine "
        "Läsion mit dem Training gemeinsam.",
    ]
    return "\n".join(lines) + "\n"


def main():
    """Schreibt den Bericht nach ``results/leakage.md`` und gibt ihn aus."""
    report = to_markdown(analyse())
    (RESULTS_DIR / "leakage.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

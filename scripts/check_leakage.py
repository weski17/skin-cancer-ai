"""Measures how much the training and test data overlap.

The script reconstructs the split of ``prepare_npy.py`` from the versioned CSV files alone
(image names and HAM10000 metadata). It needs no images, TensorFlow or OpenCV. It counts how
many test images

* are an augmented copy,
* come from the same original image as a training image,
* show the same lesion (``lesion_id``) as a training image.

Usage: ``python3 scripts/check_leakage.py`` (writes ``results/leakage.md``)
"""

import csv
import random
from pathlib import Path

import _bootstrap  # noqa: F401
from skin_cancer.paths import DATA_DIR, RESULTS_DIR

# Must match scripts/prepare_npy.py.
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
EXTENDED = {"mel", "nv", "bkl"}
RANDOM_SEED = 42


def read_rows(path: Path) -> list[dict[str, str]]:
    """Reads a CSV file as a list of dictionaries."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def source_id(image_name: str) -> str:
    """``ISIC_0027419_aug_1234_5.jpg`` -> ``ISIC_0027419`` (original image)."""
    return "_".join(image_name.rsplit(".", 1)[0].split("_")[:2])


def split_class(class_name: str) -> tuple[list[str], list[str], list[str]]:
    """Splits the image names of one class exactly like ``prepare_npy.py``.

    :return: ``(train, val, test)`` as lists of file names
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


def analyse() -> list[dict]:
    """Counts the overlaps per class."""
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


def percent(part: int, whole: int) -> str:
    """Share as a percentage with one decimal place."""
    return f"{100 * part / whole:.1f}%"


def to_markdown(results: list[dict]) -> str:
    """Formats the result as a Markdown table with a totals row."""
    total = {key: sum(r[key] for r in results) for key in results[0] if key != "class"}
    lines = [
        "# Overlap between training and test",
        "",
        "Generated with `python3 scripts/check_leakage.py` from the versioned CSV files.",
        "",
        "| Class | Train | Val | Test | Test: augmented copy "
        "| Test: original also in training | Test: lesion also in training |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for row in results + [{"class": "**total**", **total}]:
        lines.append(
            f"| {row['class']} | {row['train']:,} | {row['val']:,} | {row['test']:,} "
            f"| {row['augmented']:,} "
            f"| {row['same_image']:,} | {row['same_lesion']:,} |"
        )
    lines += [
        "",
        f"- **{percent(total['same_image'], total['test'])}** of the test images come from an "
        "original image that is also in the training set (possibly augmented).",
        f"- **{percent(total['same_lesion'], total['test'])}** show a lesion that also occurs in "
        "the training set.",
        f"- Only **{total['test'] - total['same_lesion']:,}** of {total['test']:,} test images "
        "share no lesion with the training set.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Writes the report to ``results/leakage.md`` and prints it."""
    report = to_markdown(analyse())
    (RESULTS_DIR / "leakage.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

"""Checks the balanced dataset and the ``.npy`` files for completeness.

It checks the CSV structure, labels, image count, missing and additional files, readability
of the images and the length of the ``.npy`` arrays. Exit code 0 on success, otherwise 1.

Caution: the expected values come from the first dataset version (4081 images for every
class). With the current state of 4881 images for ``mel``, ``nv`` and ``bkl``, the script
therefore reports an error for these classes.

Usage: ``python scripts/validate_dataset.py``
"""

import logging
import os
import sys
from typing import Optional

import cv2
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from skin_cancer.paths import DATA_DIR as _DATA_ROOT

# Log to the console and to a UTF-8 file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('dataset_validation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

# === PARAMETERS ===
BASE_DATA_DIR = str(_DATA_ROOT)
DATASET_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
EXPECTED_COUNT = 4081  # Expected number of images per class

KNOWN_CLASSES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']


def check_image_integrity(image_path: str) -> tuple[bool, str]:
    """Checks whether an image is readable and has a minimum size.

    :return: ``(is_valid, reason)``
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False, "Image cannot be read"

        height, width, channels = img.shape
        if height < 10 or width < 10:
            return False, f"Image too small: {width}x{height}"

        file_size = os.path.getsize(image_path)
        if file_size < 1000:  # Less than 1KB
            return False, f"File size too small: {file_size} bytes"

        return True, "OK"
    except Exception as e:
        return False, f"Error: {str(e)}"


def validate_class_directory(class_dir: str, class_name: str) -> bool:
    """Validates a class directory."""
    logging.info(f"\n=== Validating class: {class_name} ===")

    if not os.path.exists(class_dir):
        logging.error(f"Directory does not exist: {class_dir}")
        return False

    # 1. Check the CSV file
    csv_path = os.path.join(os.path.dirname(class_dir), f"{class_name}_labels.csv")
    if not os.path.exists(csv_path):
        logging.error(f"CSV file not found: {csv_path}")
        return False

    try:
        df = pd.read_csv(csv_path)
        logging.info(f"CSV file read: {len(df)} entries")

        # Check the columns
        required_columns = ["image_name", "label"]
        if not all(col in df.columns for col in required_columns):
            logging.error(
                f"CSV is missing required columns. "
                f"Found: {df.columns.tolist()}, expected: {required_columns}")
            return False

        # Check the number of entries
        if len(df) != EXPECTED_COUNT:
            logging.error(
                f"Wrong number of entries in the CSV: {len(df)}, expected: {EXPECTED_COUNT}")
            return False

        # Check that all labels are correct
        if not all(df["label"] == class_name):
            wrong_labels = df[df["label"] != class_name]
            logging.error(f"Wrong labels found: {wrong_labels['label'].unique().tolist()}")
            return False

    except Exception as e:
        logging.error(f"Error while reading the CSV: {str(e)}")
        return False

    # 2. Check the images in the directory
    image_files = [f for f in os.listdir(class_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    logging.info(f"Images found in the directory: {len(image_files)}")

    if len(image_files) != EXPECTED_COUNT:
        logging.error(
            f"Wrong number of images: {len(image_files)}, expected: {EXPECTED_COUNT}")
        return False

    # 3. Check that all images in the CSV exist in the directory
    missing_images = []
    for img_name in df["image_name"]:
        img_path = os.path.join(class_dir, img_name)
        if not os.path.exists(img_path):
            missing_images.append(img_name)

    if missing_images:
        logging.error(f"{len(missing_images)} images from the CSV are missing from the directory")
        logging.error(f"First 5 missing images: {missing_images[:5]}")
        return False

    # 4. Check that all images in the directory are in the CSV
    images_in_csv = set(df["image_name"])
    extra_images = []
    for img_name in image_files:
        if img_name not in images_in_csv:
            extra_images.append(img_name)

    if extra_images:
        logging.error(f"{len(extra_images)} images in the directory are not in the CSV")
        logging.error(f"First 5 additional images: {extra_images[:5]}")
        return False

    # 5. Check the integrity of every image
    bad_images = []
    for img_name in image_files:
        img_path = os.path.join(class_dir, img_name)
        is_valid, reason = check_image_integrity(img_path)
        if not is_valid:
            bad_images.append((img_name, reason))

    if bad_images:
        logging.error(f"Found {len(bad_images)} damaged or problematic images")
        logging.error(f"First 5 problematic images: {bad_images[:5]}")
        return False

    logging.info(f"✅ Class {class_name} validated successfully!")
    return True


def main() -> bool:
    """Validates all class folders and reports missing or unexpected classes."""
    logging.info(f"Starting dataset validation: {DATASET_DIR}")

    if not os.path.exists(DATASET_DIR):
        logging.error(f"Dataset directory does not exist: {DATASET_DIR}")
        return False

    all_valid = True
    validated_classes = []

    # Every directory is treated as a class
    for item in os.listdir(DATASET_DIR):
        class_dir = os.path.join(DATASET_DIR, item)
        if os.path.isdir(class_dir):
            validated_classes.append(item)
            class_valid = validate_class_directory(class_dir, item)
            if not class_valid:
                all_valid = False

    missing_classes = [cls for cls in KNOWN_CLASSES if cls not in validated_classes]
    if missing_classes:
        logging.error(f"Missing classes: {missing_classes}")
        all_valid = False

    extra_classes = [cls for cls in validated_classes if cls not in KNOWN_CLASSES]
    if extra_classes:
        logging.warning(f"Unexpected additional classes found: {extra_classes}")

    if all_valid:
        logging.info("\n✅ DATASET VALIDATION SUCCESSFUL!")
        logging.info(f"All {len(validated_classes)} classes were validated successfully.")
        logging.info(
            f"Every class has exactly {EXPECTED_COUNT} images and matching CSV entries.")
    else:
        logging.error("\n❌ DATASET VALIDATION FAILED!")
        logging.error("See above for details about the problems that occurred.")

    return all_valid


def validate_npy_data(npy_dir: str, expected_total: Optional[int] = None) -> bool:
    """Checks that all ``.npy`` files exist and that X and Y have the same length per split.

    :param npy_dir: folder containing the ``.npy`` files
    :param expected_total: expected total number, used only for the percentage output
    :return: ``True`` if all files exist and the lengths match
    """
    logging.info(f"\n=== Checking NPY files in directory: {npy_dir} ===")
    required_files = ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy']
    all_ok = True

    # 1. All files exist
    for fname in required_files:
        path = os.path.join(npy_dir, fname)
        if not os.path.exists(path):
            logging.error(f"❌ File missing: {fname}")
            all_ok = False

    if not all_ok:
        return False

    # 2. Open the arrays memory-mapped
    data = {f.split('.')[0]: np.load(os.path.join(npy_dir, f), mmap_mode='r')
            for f in required_files}

    # 3. X and Y have the same length
    sets = ['train', 'val', 'test']
    total_samples = 0
    for s in sets:
        X, Y = data[f"{s}X"], data[f"{s}Y"]
        total_samples += len(X)

        if len(X) != len(Y):
            logging.error(
                f"❌ {s.upper()}: number of X and Y does not match ({len(X)} vs {len(Y)})")
            all_ok = False
        else:
            logging.info(f"✅ {s.capitalize()} set: {len(X)} samples")

    # 4. Share of each split (optional)
    if expected_total:
        logging.info(f"→ Expected total number: {expected_total}")
        for s in sets:
            count = len(data[f"{s}X"])
            pct = (count / expected_total) * 100
            logging.info(f"{s.capitalize()}: {count} samples ({pct:.1f}%)")

    return all_ok


if __name__ == "__main__":
    success = main()

    npy_dir = os.path.join(BASE_DATA_DIR, "model_data", "npy_files")
    npy_ok = validate_npy_data(npy_dir, expected_total=28567)  # 19992 + 4284 + 4291

    all_ok = success and npy_ok

    exit(0 if all_ok else 1)

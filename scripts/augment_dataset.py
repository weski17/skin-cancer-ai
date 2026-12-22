"""Creates the balanced dataset from the HAM10000 images.

Input:   ``data/processed/`` with ``HAM10000_metadata.csv`` and the images (in subfolders of
         any depth). The images must already be resized to 224x224, this script does not
         resize them.
Output:  ``data/balanced_4081_augmented/<class>/`` plus ``<class>_labels.csv``.

Target size per class: 4881 for ``mel``, ``nv`` and ``bkl``, otherwise 4081. Larger classes are
randomly reduced, smaller ones are filled up with Albumentations augmentations.

Caution: augmentation happens **before** the train/val/test split (``prepare_npy.py``).
Variants of the same original therefore end up in several splits, see
``docs/EVALUATION.md``. The random selection is not seeded, so another run produces a
different dataset.

Usage: ``python scripts/augment_dataset.py``
"""

import hashlib
import logging
import os
import random
import shutil
import sys
from typing import Callable, Optional

import albumentations as A
import cv2
import pandas as pd

import _bootstrap  # noqa: F401
from skin_cancer.paths import DATA_DIR as _DATA_ROOT

# Log to the console and to a UTF-8 file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('dataset_augmentation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

# === PARAMETERS ===
BASE_DATA_DIR = str(_DATA_ROOT)
DATA_DIR = os.path.join(BASE_DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
DEFAULT_TARGET_COUNT = 4081
EXTENDED_CLASSES = {"mel", "nv", "bkl"}
EXTENDED_TARGET_COUNT = 4881
METADATA_FILE = os.path.join(DATA_DIR, "HAM10000_metadata.csv")


def get_target_count(label: str) -> int:
    """Target number of images for the class ``label``."""
    return EXTENDED_TARGET_COUNT if label in EXTENDED_CLASSES else DEFAULT_TARGET_COUNT


def get_full_image_path(image_id: str) -> Optional[str]:
    """Searches for an image recursively in all subfolders."""
    for root, dirs, files in os.walk(DATA_DIR):
        possible_file_names = [
            f"{image_id}.jpg",
            f"{image_id}.png",
            f"{image_id}.jpeg"
        ]
        for filename in possible_file_names:
            full_path = os.path.join(root, filename)
            if os.path.exists(full_path):
                return full_path

    logging.error(f"Image not found: {image_id}")
    return None


# === UNIQUENESS CHECK ===
def compute_image_hash(image) -> str:
    """Computes a hash of an image to detect duplicates."""
    # Downscale for faster hashing
    resized = cv2.resize(image, (32, 32))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else resized
    # MD5 of the grayscale pixels: finds identical thumbnails, not a perceptual hash
    return hashlib.md5(gray.tobytes()).hexdigest()


class HashTracker:
    """Tracks image hashes to ensure uniqueness."""

    def __init__(self) -> None:
        """Starts with an empty set of hashes."""
        self.hashes = set()
        self.duplicate_count = 0

    def is_unique(self, image) -> bool:
        """Checks, based on its hash, whether an image is unique."""
        img_hash = compute_image_hash(image)
        if img_hash in self.hashes:
            self.duplicate_count += 1
            return False
        self.hashes.add(img_hash)
        return True

    def get_stats(self) -> dict[str, int]:
        """Returns statistics."""
        return {
            "unique_images": len(self.hashes),
            "duplicate_count": self.duplicate_count
        }


# === AUGMENTATION PIPELINES PER CLASS ===
def get_augmentation_pipeline_for_class(class_name: str) -> A.Compose:
    """Albumentations pipeline per class group.

    The three known class groups use flips, 90-degree rotations and a slight scaling with
    center crop; brightness/contrast and blurring differ between the groups. Any other class
    is only flipped horizontally.
    """
    if class_name in ["mel", "nv", "bkl"]:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.6),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.MotionBlur(blur_limit=1, p=0.2),
            A.GaussianBlur(blur_limit=1, p=0.2),
            A.Compose([
                A.RandomScale(scale_limit=(0, 0.03), p=0.2),  # Enlarges by up to 3%
                A.CenterCrop(height=224, width=224, p=1.0)  # Center crop to 224x224
            ], p=0.2)
        ])
    elif class_name in ["akiec", "bcc"]:
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.6),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.2, p=0.4),
            A.MotionBlur(blur_limit=1, p=0.2),
            A.GaussianBlur(blur_limit=1, p=0.3),
            A.Compose([
                A.RandomScale(scale_limit=(0, 0.02), p=0.2),  # Enlarges by up to 2%
                A.CenterCrop(height=224, width=224, p=1.0)  # Center crop to 224x224
            ], p=0.2)
        ])
    elif class_name in ["df", "vasc"]:
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.6),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.2, p=0.4),
            A.GaussianBlur(blur_limit=0, p=0.3),
            A.Compose([
                A.RandomScale(scale_limit=(0, 0.03), p=0.5),  # Enlarges by up to 3%
                A.CenterCrop(height=224, width=224, p=1.0)  # Center crop to 224x224
            ], p=0.2)
        ])
    else:
        return A.Compose([A.HorizontalFlip(p=1.0)])


def get_high_variance_pipeline() -> A.Compose:
    """Stronger augmentation as a fallback if not enough unique images are produced."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.GaussianBlur(blur_limit=1, p=0.3),
        A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=30, p=0.8),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
    ])


# === READ THE CSV ===
try:
    df = pd.read_csv(METADATA_FILE)
    logging.info(f"Metadata loaded successfully: {METADATA_FILE}")
except Exception as e:
    logging.error(f"Error while loading the metadata: {e}")
    raise

# Resolve the image paths
df['path'] = df['image_id'].apply(get_full_image_path)

# Check for invalid paths
invalid_paths = df[df['path'].isna()]
if len(invalid_paths) > 0:
    logging.warning(f"Number of invalid image paths: {len(invalid_paths)}")
    logging.warning("Invalid image IDs:")
    logging.warning(invalid_paths['image_id'].tolist())

# Keep valid paths only
df = df.dropna(subset=['path'])

# === PROCESSING PER CLASS ===
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tracking for the overall statistics
total_original_images = 0
total_augmented_images = 0
class_hash_trackers = {}

for label in df['dx'].unique():
    # Dynamic target count per class
    TARGET_COUNT = get_target_count(label)
    logging.info(f"Processing class: {label} with target count {TARGET_COUNT}")

    # Initialize the hash tracker for this class
    hash_tracker = HashTracker()
    class_hash_trackers[label] = hash_tracker

    class_df = df[df['dx'] == label]
    images = class_df['path'].tolist()
    current_count = len(images)
    total_original_images += current_count

    logging.info(f"Class '{label}': found {current_count} original images")

    class_out_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(class_out_dir, exist_ok=True)
    final_records = []

    aug_pipeline = get_augmentation_pipeline_for_class(label)

    # Classes with more than TARGET_COUNT images: random selection
    if current_count > TARGET_COUNT:
        selected_images = random.sample(images, TARGET_COUNT)
        for path in selected_images:
            dest = os.path.join(class_out_dir, os.path.basename(path))
            try:
                img = cv2.imread(path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if hash_tracker.is_unique(img_rgb):
                    shutil.copy(path, dest)
                    final_records.append([os.path.basename(dest), label])
                else:
                    logging.warning(f"Duplicate detected and skipped: {path}")
            except Exception as e:
                logging.error(f"Error while copying {path}: {e}")
        logging.info(f"Class '{label}': reduced to {len(final_records)} images")
    else:
        # Copy the originals
        for path in images:
            dest = os.path.join(class_out_dir, os.path.basename(path))
            try:
                img = cv2.imread(path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if hash_tracker.is_unique(img_rgb):
                    shutil.copy(path, dest)
                    final_records.append([os.path.basename(dest), label])
                else:
                    logging.warning(f"Duplicate detected and skipped: {path}")
            except Exception as e:
                logging.error(f"Error while copying {path}: {e}")

        # Augment
        needed = TARGET_COUNT - len(final_records)
        logging.info(f"Augmenting {needed} images for class '{label}'")
        augmented_count = 0
        max_attempts = needed * 5
        attempt_count = 0
        while augmented_count < needed and attempt_count < max_attempts:
            try:
                img_path = random.choice(images)
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                augmented = aug_pipeline(image=image)
                aug_img = augmented["image"]
                if hash_tracker.is_unique(aug_img):
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_aug_{random.randint(1000, 9999)}_{augmented_count}.jpg"
                    new_path = os.path.join(class_out_dir, new_name)
                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    final_records.append([new_name, label])
                    augmented_count += 1
                    if augmented_count % 100 == 0:
                        logging.info(f"  - {augmented_count}/{needed} images augmented")
                else:
                    logging.debug("Duplicate detected during augmentation, trying again")
                attempt_count += 1
            except Exception as e:
                logging.error(f"Error during augmentation for {label}: {e}")
                attempt_count += 1

        # Report on duplicates
        hash_stats = hash_tracker.get_stats()
        logging.info(
            f"Uniqueness report for {label}: {hash_stats['unique_images']} unique images, "
            f"{hash_stats['duplicate_count']} duplicates detected")

        if len(final_records) < TARGET_COUNT:
            logging.warning(
                f"Could not create enough unique images for {label}. "
                f"Required: {TARGET_COUNT}, created: {len(final_records)}")
            logging.info("Trying a final augmentation with higher variance...")
            high_variance_pipeline = get_high_variance_pipeline()
            still_needed = TARGET_COUNT - len(final_records)
            last_attempt_count = 0
            max_last_attempts = still_needed * 10
            while len(final_records) < TARGET_COUNT and last_attempt_count < max_last_attempts:
                try:
                    img_path = random.choice(images)
                    image = cv2.imread(img_path)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    augmented = high_variance_pipeline(image=image)
                    aug_img = augmented["image"]
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_final_{random.randint(10000, 99999)}.jpg"
                    new_path = os.path.join(class_out_dir, new_name)
                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    final_records.append([new_name, label])
                    last_attempt_count += 1
                except Exception as e:
                    logging.error(f"Error during the final augmentation for {label}: {e}")
                    last_attempt_count += 1

        if len(final_records) > TARGET_COUNT:
            logging.info(f"Too many images created, reducing to {TARGET_COUNT}")
            final_records = final_records[:TARGET_COUNT]

    # Save the CSV
    class_csv = os.path.join(OUTPUT_DIR, f"{label}_labels.csv")
    try:
        pd.DataFrame(final_records, columns=["image_name", "label"]).to_csv(class_csv, index=False)
        logging.info(f"CSV for {label} saved successfully")
    except Exception as e:
        logging.error(f"Error while saving the CSV for {label}: {e}")

    logging.info(f"Class '{label}': {len(final_records)} images after processing")
    total_augmented_images += max(0, len(final_records) - current_count)


# === FINAL DATA VALIDATION ===
def validate_dataset(
        output_dir: str, get_target_count_fn: Callable[[str], int]
) -> tuple[bool, dict]:
    """Checks image count, CSV entries, missing files and exact duplicates per class.

    :return: ``(all_valid, details per class)``
    """
    logging.info("\n🔍 FINAL DATA VALIDATION:")
    total_valid = True
    class_results = {}
    validation_details = {}

    for label in os.listdir(output_dir):
        label_path = os.path.join(output_dir, label)
        if not os.path.isdir(label_path):
            continue

        image_files = [f for f in os.listdir(label_path)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        csv_file = os.path.join(output_dir, f"{label}_labels.csv")
        target_count = get_target_count_fn(label)

        if not os.path.exists(csv_file):
            logging.error(f"Missing CSV for class {label}")
            total_valid = False
            class_results[label] = False
            validation_details[label] = {
                "valid": False,
                "problem": "missing_csv",
                "images_count": len(image_files),
                "csv_count": 0,
                "missing_count": 0
            }
            continue

        images_valid = len(image_files) == target_count
        if not images_valid:
            logging.error(f"{label}: wrong number of images. "
                          f"Expected: {target_count}, found: {len(image_files)}")
            total_valid = False
        else:
            logging.info(f"{label}: {len(image_files)} images correct")

        csv_valid = True
        missing_images = []
        try:
            df_csv = pd.read_csv(csv_file)
            csv_count = len(df_csv)
            if csv_count != target_count:
                logging.error(f"{label}: CSV entries do not match. "
                              f"Expected: {target_count}, found: {csv_count}")
                total_valid = False
                csv_valid = False
            missing_images = [img for img in df_csv['image_name']
                              if not os.path.exists(os.path.join(label_path, img))]
            if missing_images:
                logging.error(
                    f"{label}: {len(missing_images)} images are missing from the directory")
                total_valid = False
                csv_valid = False
                if len(missing_images) <= 10:
                    logging.error(f"Missing images: {missing_images}")
        except Exception as e:
            logging.error(f"Error while reading the CSV for {label}: {e}")
            total_valid = False
            csv_valid = False
            csv_count = 0

        duplicate_found = False
        if images_valid and csv_valid:
            logging.info(f"Checking uniqueness for class {label}...")
            unique_checker = HashTracker()
            for img_file in image_files:
                img_path = os.path.join(label_path, img_file)
                try:
                    img = cv2.imread(img_path)
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    if not unique_checker.is_unique(img_rgb):
                        logging.error(f"Duplicate found in the final dataset: {img_file}")
                        duplicate_found = True
                        total_valid = False
                        break
                except Exception as e:
                    logging.error(f"Error while checking uniqueness: {img_file}, {e}")
            if not duplicate_found:
                logging.info(f"All images in class {label} are unique!")
        class_results[label] = images_valid and csv_valid and not duplicate_found
        validation_details[label] = {
            "valid": class_results[label],
            "problem": (
                "none" if class_results[label]
                else "duplicates" if duplicate_found
                else "missing_images" if missing_images
                else "count_mismatch" if not images_valid or not csv_valid
                else "unknown"
            ),
            "images_count": len(image_files),
            "csv_count": csv_count,
            "missing_images": missing_images
        }

    if total_valid:
        logging.info("✅ ALL DATA VALIDATED SUCCESSFULLY!")
    else:
        logging.error("❌ VALIDATION ERRORS FOUND!")
        for label, result in class_results.items():
            status = "✅" if result else "❌"
            logging.info(f"{status} {label}")
    return total_valid, validation_details


def fix_missing_images(
        label: str,
        details: dict,
        original_images: dict[str, list[str]],
        get_target_count_fn: Callable[[str], int],
) -> bool:
    """Creates missing images for a class.

    :return: ``True`` if the class has its target number of images afterwards
    """
    label_path = os.path.join(OUTPUT_DIR, label)
    csv_file = os.path.join(OUTPUT_DIR, f"{label}_labels.csv")
    if not os.path.exists(label_path) or not os.path.isdir(label_path):
        logging.error(f"Directory for class {label} does not exist")
        return False
    try:
        df_csv = pd.read_csv(csv_file)
    except Exception as e:
        logging.error(f"Error while loading the CSV for {label}: {e}")
        return False

    image_files = [f for f in os.listdir(label_path)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    target_count = get_target_count_fn(label)
    missing_count = target_count - len(image_files)
    if missing_count <= 0:
        logging.info(f"No images are missing for class {label}")
        return True

    logging.info(f"Creating {missing_count} missing images for class {label}")
    source_images = original_images.get(label, [])
    if not source_images:
        source_images = [os.path.join(label_path, f) for f in image_files]
    if not source_images:
        logging.error(f"No source images for augmentation in class {label}")
        return False

    hash_tracker = HashTracker()
    for img_file in image_files:
        img_path = os.path.join(label_path, img_file)
        try:
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            hash_tracker.is_unique(img_rgb)
        except Exception as e:
            logging.error(f"Error while hashing {img_path}: {e}")

    augmentation = get_high_variance_pipeline()
    new_records = []
    generated_count = 0
    attempt_count = 0
    max_attempts = missing_count * 10

    while generated_count < missing_count and attempt_count < max_attempts:
        try:
            img_path = random.choice(source_images)
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                augmented = augmentation(image=img_rgb)
                aug_img = augmented["image"]
                if hash_tracker.is_unique(aug_img):
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_fix_{random.randint(10000, 99999)}.jpg"
                    new_path = os.path.join(label_path, new_name)
                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    new_records.append({"image_name": new_name, "label": label})
                    generated_count += 1
                    if generated_count % 10 == 0:
                        logging.info(
                            f"  - {generated_count}/{missing_count} missing images created")
            else:
                logging.warning(f"Source image does not exist: {img_path}")
            attempt_count += 1
        except Exception as e:
            logging.error(f"Error while repairing {label}: {e}")
            attempt_count += 1

    if new_records:
        try:
            new_df = pd.DataFrame(new_records)
            updated_df = pd.concat([df_csv, new_df], ignore_index=True)
            updated_df.to_csv(csv_file, index=False)
            logging.info(f"Added {len(new_records)} new images to the CSV")
            image_files = [f for f in os.listdir(label_path)
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            logging.info(f"Current number of images: {len(image_files)}/{target_count}")
            return len(image_files) == target_count
        except Exception as e:
            logging.error(f"Error while updating the CSV: {e}")
            return False
    else:
        logging.error(f"No new images created for {label}")
        return False


# === SUMMARY, VALIDATION AND REPAIR ===
logging.info("\n🏁 Summary:")
logging.info(f"Total number of original images: {total_original_images}")
logging.info(f"Total number of augmented images: {total_augmented_images}")
total_end_images = sum(len([f for f in os.listdir(os.path.join(OUTPUT_DIR, label))
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                       for label in os.listdir(OUTPUT_DIR)
                       if os.path.isdir(os.path.join(OUTPUT_DIR, label)))
logging.info(f"Total number of final images: {total_end_images}")
logging.info(f"Target count per class: (varies: 4081 or 4881)")

# Run the validation
validation_result, validation_details = validate_dataset(OUTPUT_DIR, get_target_count)

# Keep the original images per class for repairs
original_images_by_class = {}
for label in df['dx'].unique():
    original_images_by_class[label] = df[df['dx'] == label]['path'].tolist()

if not validation_result:
    logging.info("\n🔧 STARTING REPAIR OF PROBLEMATIC CLASSES")
    fixed_classes = []
    for label, details in validation_details.items():
        if not details["valid"]:
            logging.info(f"Repairing class {label} with problem: {details['problem']}")
            if details["images_count"] < get_target_count(label):
                fixed = fix_missing_images(
                    label, details, original_images_by_class, get_target_count)
                if fixed:
                    fixed_classes.append(label)
                    logging.info(f"✅ Class {label} repaired successfully")
                else:
                    logging.error(f"❌ Repair of class {label} failed")
    if fixed_classes:
        logging.info(f"Repaired classes: {', '.join(fixed_classes)}")
        logging.info("\n🔍 VALIDATING AGAIN AFTER REPAIR")
        final_validation, _ = validate_dataset(OUTPUT_DIR, get_target_count)
        if final_validation:
            logging.info("✅ ALL DATA VALIDATED SUCCESSFULLY AFTER REPAIR!")
        else:
            logging.warning("⚠️ Validation problems remain after repair")
    else:
        logging.warning("⚠️ No class could be repaired")
else:
    logging.info("✅ Processing finished: all classes were processed correctly")

"""Splits the balanced dataset into train/val/test and saves ``.npy`` files.

Input:   ``data/balanced_4081_augmented/`` (from ``augment_dataset.py``).
Output:  ``data/model_data/{train,validate,test}/`` (copies of the images) and
         ``data/model_data/npy_files/{train,val,test}{X,Y}.npy`` plus the class mapping.

The split is seeded (``42 + class index``) and fixed per class:

====================  =====  ===  ====
Classes               Train  Val  Test
====================  =====  ===  ====
mel, nv, bkl           3657  612   612
akiec, bcc, df, vasc   2856  612   613
====================  =====  ===  ====

Caution: the split is by file name, not by source image or lesion. The consequences are
described in ``docs/EVALUATION.md`` and can be recomputed with ``check_leakage.py``.

Usage: ``python scripts/prepare_npy.py``
"""

import os
import numpy as np
import pandas as pd
import cv2
import random
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
import logging
from pathlib import Path
import shutil

import _bootstrap  # noqa: F401
from skin_cancer.paths import DATA_DIR as _DATA_ROOT

# Set up the logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
)
logger = logging.getLogger(__name__)

# Configuration
BASE_DATA_DIR = str(_DATA_ROOT)
INPUT_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
OUTPUT_DIR = os.path.join(BASE_DATA_DIR, "model_data")
NPY_DIR = os.path.join(OUTPUT_DIR, "npy_files")

# Data split
TRAIN_RATIO = 0.7  # 70%
VAL_RATIO = 0.15   # 15%
TEST_RATIO = 0.15  # 15%

# For non-extended classes (4081 images per class)
IMAGES_PER_CLASS = 4081
TRAIN_IMAGES = int(IMAGES_PER_CLASS * TRAIN_RATIO)  # approx. 2857 per class
VAL_IMAGES = int(IMAGES_PER_CLASS * VAL_RATIO)        # approx. 612 per class
TEST_IMAGES = IMAGES_PER_CLASS - TRAIN_IMAGES - VAL_IMAGES  # approx. 612 per class

# Known classes
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# Seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def get_split_counts(class_name):
    """
    Returns the target counts per class.
    For the classes 'mel', 'nv' and 'bkl', an extra 800 images in the training set are taken into account.
    That means:
      - For 'mel', 'nv', 'bkl': total = 4081 + 800 = 4881,
          train = 2857 + 800 = 3657, val = 612, test = 612.
      - For all other classes: total = 4081, train = 2857, val = 612, test = 612.
    """
    if class_name in ['mel', 'nv', 'bkl']:
        total = 4081 + 800  # 4881 images in total
        train = 2857 + 800  # 3657 images in the train set
        val = 612
        test = 612
    else:
        total = IMAGES_PER_CLASS  # 4081 images
        train = TRAIN_IMAGES     # approx. 2857
        val = VAL_IMAGES         # approx. 612
        test = TEST_IMAGES       # approx. 612
    return total, train, val, test

def create_directories():
    """Creates the required directories."""
    # Main output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Directory for NPY files
    os.makedirs(NPY_DIR, exist_ok=True)

    # Directories for train/val/test
    dirs = ['train', 'validate', 'test']
    for dir_name in dirs:
        os.makedirs(os.path.join(OUTPUT_DIR, dir_name), exist_ok=True)
        # Subdirectories for every class
        for class_name in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, dir_name, class_name), exist_ok=True)

    logger.info(f"Directories created in {OUTPUT_DIR}")

def load_and_normalize_image(img_path):
    """Loads an image and normalizes it to values between 0 and 1 (RGB)."""
    try:
        img = cv2.imread(img_path)
        if img is None:
            logger.error(f"Image could not be loaded: {img_path}")
            return np.zeros((224, 224, 3), dtype=np.float32)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        return img
    except Exception as e:
        logger.error(f"Error while loading image {img_path}: {e}")
        return np.zeros((224, 224, 3), dtype=np.float32)

def load_and_split_data():
    """Loads all images and splits them into train/val/test."""
    logger.info("Starting to load and split the data...")

    # Arrays for images and labels per set
    train_images = []
    train_labels = []
    val_images = []
    val_labels = []
    test_images = []
    test_labels = []

    # Prepare one-hot encoding for the classes
    class_to_index = {cls: idx for idx, cls in enumerate(CLASSES)}
    try:
        encoder = OneHotEncoder(sparse_output=False, categories=[range(len(CLASSES))])
    except TypeError:
        encoder = OneHotEncoder(sparse=False, categories=[range(len(CLASSES))])
    encoder.fit(np.array(list(range(len(CLASSES)))).reshape(-1, 1))

    # Track the copied files
    copied_files = {'train': 0, 'validate': 0, 'test': 0}

    # Load and split the images of every class
    for class_idx, class_name in enumerate(CLASSES):
        logger.info(f"Processing class: {class_name}")
        # Load the CSV file with image names and labels
        csv_path = os.path.join(INPUT_DIR, f"{class_name}_labels.csv")
        class_dir = os.path.join(INPUT_DIR, class_name)
        df = pd.read_csv(csv_path)
        image_names = df['image_name'].tolist()
        # Shuffle reproducibly (a different seed per class)
        random.seed(RANDOM_SEED + class_idx)
        random.shuffle(image_names)

        # Target counts per class
        total_images, train_count, val_count, test_count = get_split_counts(class_name)
        logger.info(f"  - Target: Total={total_images}, Train={train_count}, Val={val_count}, Test={test_count}")

        # Split into train/val/test
        train_names = image_names[:train_count]
        val_names = image_names[train_count:train_count + val_count]
        test_names = image_names[train_count + val_count: train_count + val_count + test_count]

        logger.info(f"  - Split: Train={len(train_names)}, Val={len(val_names)}, Test={len(test_names)}")

        # One-hot label for the current class
        one_hot_label = encoder.transform([[class_idx]])[0]

        # Load and copy the images
        for img_name in train_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            train_images.append(img)
            train_labels.append(one_hot_label)
            dest_path = os.path.join(OUTPUT_DIR, 'train', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['train'] += 1

        for img_name in val_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            val_images.append(img)
            val_labels.append(one_hot_label)
            dest_path = os.path.join(OUTPUT_DIR, 'validate', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['validate'] += 1

        for img_name in test_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            test_images.append(img)
            test_labels.append(one_hot_label)
            dest_path = os.path.join(OUTPUT_DIR, 'test', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['test'] += 1

    # Convert to NumPy arrays
    train_X = np.array(train_images)
    train_y = np.array(train_labels)
    val_X = np.array(val_images)
    val_y = np.array(val_labels)
    test_X = np.array(test_images)
    test_y = np.array(test_labels)

    logger.info(f"Data split and loaded. Shapes:")
    logger.info(f"  - Train X: {train_X.shape}, Train y: {train_y.shape}")
    logger.info(f"  - Val X: {val_X.shape}, Val y: {val_y.shape}")
    logger.info(f"  - Test X: {test_X.shape}, Test y: {test_y.shape}")
    logger.info(f"Copied files: Train={copied_files['train']}, Validate={copied_files['validate']}, Test={copied_files['test']}")

    return {
        'train_X': train_X,
        'train_y': train_y,
        'val_X': val_X,
        'val_y': val_y,
        'test_X': test_X,
        'test_y': test_y,
        'class_mapping': CLASSES
    }

def save_as_npy(data_dict):
    """Saves the data as NPY files."""
    logger.info("Saving the data as NPY files...")
    np.save(os.path.join(NPY_DIR, 'trainX.npy'), data_dict['train_X'])
    np.save(os.path.join(NPY_DIR, 'trainY.npy'), data_dict['train_y'])
    np.save(os.path.join(NPY_DIR, 'valX.npy'), data_dict['val_X'])
    np.save(os.path.join(NPY_DIR, 'valY.npy'), data_dict['val_y'])
    np.save(os.path.join(NPY_DIR, 'testX.npy'), data_dict['test_X'])
    np.save(os.path.join(NPY_DIR, 'testY.npy'), data_dict['test_y'])
    class_mapping = np.array(data_dict['class_mapping'])
    np.save(os.path.join(NPY_DIR, 'class_mapping.npy'), class_mapping)
    with open(os.path.join(NPY_DIR, 'class_mapping.txt'), 'w') as f:
        f.write("Mapping of class indices to class names:\n\n")
        for idx, cls in enumerate(data_dict['class_mapping']):
            f.write(f"Index {idx}: {cls}\n")
        f.write("\nFor one-hot encoded labels this means:\n")
        for idx, cls in enumerate(data_dict['class_mapping']):
            one_hot = ['0'] * len(data_dict['class_mapping'])
            one_hot[idx] = '1'
            f.write(f"{cls}: [{', '.join(one_hot)}]\n")
    logger.info(f"NPY files saved to {NPY_DIR}")
    for file_name in ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy', 'class_mapping.npy']:
        file_path = os.path.join(NPY_DIR, file_name)
        file_size = os.path.getsize(file_path) / (1024 * 1024)
        logger.info(f"  - {file_name}: {file_size:.2f} MB")

def validate_data(data_dict):
    """Checks whether the data was split correctly."""
    logger.info("Validating the data split...")
    train_samples = data_dict['train_X'].shape[0]
    val_samples = data_dict['val_X'].shape[0]
    test_samples = data_dict['test_X'].shape[0]
    expected_train = TRAIN_IMAGES * len(CLASSES)
    expected_val = VAL_IMAGES * len(CLASSES)
    expected_test = TEST_IMAGES * len(CLASSES)
    logger.info(f"Train: {train_samples}/{expected_train} images")
    logger.info(f"Val: {val_samples}/{expected_val} images")
    logger.info(f"Test: {test_samples}/{expected_test} images")
    train_labels = np.argmax(data_dict['train_y'], axis=1)
    val_labels = np.argmax(data_dict['val_y'], axis=1)
    test_labels = np.argmax(data_dict['test_y'], axis=1)
    logger.info("Class distribution:")
    for idx, cls in enumerate(CLASSES):
        train_count = np.sum(train_labels == idx)
        val_count = np.sum(val_labels == idx)
        test_count = np.sum(test_labels == idx)
        logger.info(f"  - {cls}: Train={train_count}, Val={val_count}, Test={test_count}")
    min_val = np.min(data_dict['train_X'])
    max_val = np.max(data_dict['train_X'])
    logger.info(f"Value range: Min={min_val}, Max={max_val}")
    if min_val < 0 or max_val > 1:
        logger.warning("WARNING: normalization is not in the range [0,1]!")
    else:
        logger.info("Normalization is correctly in the range [0,1]")

def display_random_samples(data_dict):
    """Displays random examples from the dataset."""
    logger.info("Showing random examples...")
    sets = ['train', 'val', 'test']
    chosen_sets = random.sample(sets, 2)
    plt.figure(figsize=(12, 6))
    for i, set_name in enumerate(chosen_sets):
        if set_name == 'train':
            X = data_dict['train_X']
            y = data_dict['train_y']
        elif set_name == 'val':
            X = data_dict['val_X']
            y = data_dict['val_y']
        else:
            X = data_dict['test_X']
            y = data_dict['test_y']
        idx = random.randint(0, len(X) - 1)
        img = X[idx]
        label_idx = np.argmax(y[idx])
        label = data_dict['class_mapping'][label_idx]
        plt.subplot(1, 2, i + 1)
        plt.imshow(img)
        plt.title(f"{set_name.capitalize()}-Set: {label}")
        plt.axis('off')
    sample_img_path = os.path.join(NPY_DIR, 'sample_images.png')
    plt.savefig(sample_img_path)
    logger.info(f"Example images saved to: {sample_img_path}")
    plt.tight_layout()
    plt.show()

def verify_directory_structure():
    """Checks whether the directory structure was created correctly."""
    logger.info("Checking the directory structure...")
    all_valid = True
    for dir_name in ['train', 'validate', 'test']:
        dir_path = os.path.join(OUTPUT_DIR, dir_name)
        if not os.path.exists(dir_path):
            logger.error(f"Directory {dir_path} does not exist!")
            all_valid = False
            continue
        total_class_images = 0
        for class_name in CLASSES:
            class_dir = os.path.join(dir_path, class_name)
            if not os.path.exists(class_dir):
                logger.error(f"Class directory {class_dir} is missing!")
                all_valid = False
                continue
            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            expected = TRAIN_IMAGES if dir_name == 'train' else VAL_IMAGES if dir_name == 'validate' else TEST_IMAGES
            if len(image_files) != expected:
                logger.error(f"{dir_name}/{class_name}: found {len(image_files)} images, expected {expected}!")
                all_valid = False
            else:
                logger.info(f"{dir_name}/{class_name}: {len(image_files)} images ✓")
            total_class_images += len(image_files)
        logger.info(f"Total {dir_name}: {total_class_images} images")
    if not os.path.exists(NPY_DIR):
        logger.error(f"NPY directory {NPY_DIR} does not exist!")
        all_valid = False
    else:
        required_files = ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy', 'class_mapping.npy']
        for file_name in required_files:
            file_path = os.path.join(NPY_DIR, file_name)
            if not os.path.exists(file_path):
                logger.error(f"NPY file {file_path} is missing!")
                all_valid = False
            else:
                file_size = os.path.getsize(file_path) / (1024 * 1024)
                logger.info(f"{file_name}: {file_size:.2f} MB ✓")
    if all_valid:
        logger.info("Directory structure is correct! ✓")
    else:
        logger.error("Problems found in the directory structure! ✗")
    return all_valid

def main():
    """Main function."""
    logger.info("=====================================================")
    logger.info("STARTING DATA PREPARATION")
    logger.info("=====================================================")
    create_directories()
    data_dict = load_and_split_data()
    validate_data(data_dict)
    save_as_npy(data_dict)
    is_valid = verify_directory_structure()
    display_random_samples(data_dict)
    if is_valid:
        logger.info("=====================================================")
        logger.info("DATA PREPARATION COMPLETED SUCCESSFULLY! ✓")
        logger.info("=====================================================")
        logger.info(f"NPY files: {NPY_DIR}")
        logger.info(f"Structured directories: {OUTPUT_DIR}")
        logger.info(f"Train: {TRAIN_IMAGES} images per class (for non-extended classes) and 2857+800 for extended classes")
        logger.info(f"Validate: {VAL_IMAGES} images per class")
        logger.info(f"Test: {TEST_IMAGES} images per class")
        logger.info(f"Total number of classes: {len(CLASSES)}")
        logger.info(f"Classes: {', '.join(CLASSES)}")
        logger.info("=====================================================")
    else:
        logger.error("=====================================================")
        logger.error("ERROR IN DATA PREPARATION! ✗")
        logger.error("=====================================================")

if __name__ == "__main__":
    main()

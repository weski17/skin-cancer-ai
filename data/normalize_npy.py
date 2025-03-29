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

# Logger einrichten
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
)
logger = logging.getLogger(__name__)

# Konfiguration
BASE_DATA_DIR = r"C:\Users\Wael\Desktop\Projekts\skin-cancer-ai\data"
INPUT_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
OUTPUT_DIR = os.path.join(BASE_DATA_DIR, "model_data")
NPY_DIR = os.path.join(OUTPUT_DIR, "npy_files")

# Aufteilung der Daten
TRAIN_RATIO = 0.7  # 70%
VAL_RATIO = 0.15  # 15%
TEST_RATIO = 0.15  # 15%

# Berechnung der Anzahl pro Klasse
IMAGES_PER_CLASS = 4081
TRAIN_IMAGES = int(IMAGES_PER_CLASS * TRAIN_RATIO)  # 2857 pro Klasse
VAL_IMAGES = int(IMAGES_PER_CLASS * VAL_RATIO)  # 612 pro Klasse
TEST_IMAGES = IMAGES_PER_CLASS - TRAIN_IMAGES - VAL_IMAGES  # 612 pro Klasse (Rest)

# Bekannte Klassen
CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# Seed für Reproduzierbarkeit
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def create_directories():
    """Erstellt die benötigten Verzeichnisse"""
    # Haupt-Ausgabeverzeichnis
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Verzeichnis für NPY-Dateien
    os.makedirs(NPY_DIR, exist_ok=True)

    # Verzeichnisse für Train/Val/Test
    dirs = ['train', 'validate', 'test']
    for dir_name in dirs:
        os.makedirs(os.path.join(OUTPUT_DIR, dir_name), exist_ok=True)

        # Unterverzeichnisse für jede Klasse
        for class_name in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, dir_name, class_name), exist_ok=True)

    logger.info(f"Verzeichnisse erstellt in {OUTPUT_DIR}")


def load_and_split_data():
    """Lädt alle Bilder und teilt sie in Train/Val/Test auf"""
    logger.info("Starte Laden und Aufteilen der Daten...")

    # Arrays für Bilder und Labels pro Set
    train_images = []
    train_labels = []
    val_images = []
    val_labels = []
    test_images = []
    test_labels = []

    # One-Hot-Encoding für Klassen vorbereiten
    class_to_index = {cls: idx for idx, cls in enumerate(CLASSES)}

    # Für neuere scikit-learn Versionen
    try:
        encoder = OneHotEncoder(sparse_output=False, categories=[range(len(CLASSES))])
    except TypeError:
        # Fallback für ältere Versionen
        encoder = OneHotEncoder(sparse=False, categories=[range(len(CLASSES))])

    encoder.fit(np.array(list(range(len(CLASSES)))).reshape(-1, 1))

    # Tracking der kopierten Dateien
    copied_files = {
        'train': 0,
        'validate': 0,
        'test': 0
    }

    # Für jede Klasse Bilder laden und aufteilen
    for class_idx, class_name in enumerate(CLASSES):
        logger.info(f"Verarbeite Klasse: {class_name}")

        # CSV-Datei mit Bildnamen und Labels laden
        csv_path = os.path.join(INPUT_DIR, f"{class_name}_labels.csv")
        class_dir = os.path.join(INPUT_DIR, class_name)

        # CSV lesen
        df = pd.read_csv(csv_path)

        # Alle Bildpfade
        image_names = df['image_name'].tolist()

        # Zufällig mischen (mit gleichem Seed für Reproduzierbarkeit)
        random.seed(RANDOM_SEED + class_idx)  # Verschiedene Seeds für verschiedene Klassen
        random.shuffle(image_names)

        # Aufteilen in Train/Val/Test
        train_names = image_names[:TRAIN_IMAGES]
        val_names = image_names[TRAIN_IMAGES:TRAIN_IMAGES + VAL_IMAGES]
        test_names = image_names[TRAIN_IMAGES + VAL_IMAGES:]

        logger.info(f"  - Train: {len(train_names)}, Val: {len(val_names)}, Test: {len(test_names)}")

        # Label für die aktuelle Klasse (One-Hot)
        one_hot_label = encoder.transform([[class_idx]])[0]

        # Bilder laden und in entsprechende Arrays einfügen
        for img_name in train_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            train_images.append(img)
            train_labels.append(one_hot_label)

            # Bild in strukturiertes Verzeichnis kopieren
            dest_path = os.path.join(OUTPUT_DIR, 'train', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['train'] += 1

        for img_name in val_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            val_images.append(img)
            val_labels.append(one_hot_label)

            # Bild in strukturiertes Verzeichnis kopieren
            dest_path = os.path.join(OUTPUT_DIR, 'validate', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['validate'] += 1

        for img_name in test_names:
            img_path = os.path.join(class_dir, img_name)
            img = load_and_normalize_image(img_path)
            test_images.append(img)
            test_labels.append(one_hot_label)

            # Bild in strukturiertes Verzeichnis kopieren
            dest_path = os.path.join(OUTPUT_DIR, 'test', class_name, img_name)
            shutil.copy(img_path, dest_path)
            copied_files['test'] += 1

    # Konvertieren in NumPy Arrays
    train_X = np.array(train_images)
    train_y = np.array(train_labels)
    val_X = np.array(val_images)
    val_y = np.array(val_labels)
    test_X = np.array(test_images)
    test_y = np.array(test_labels)

    logger.info(f"Daten aufgeteilt und geladen. Formen:")
    logger.info(f"  - Train X: {train_X.shape}, Train y: {train_y.shape}")
    logger.info(f"  - Val X: {val_X.shape}, Val y: {val_y.shape}")
    logger.info(f"  - Test X: {test_X.shape}, Test y: {test_y.shape}")
    logger.info(
        f"Kopierte Dateien: Train={copied_files['train']}, Validate={copied_files['validate']}, Test={copied_files['test']}")

    return {
        'train_X': train_X,
        'train_y': train_y,
        'val_X': val_X,
        'val_y': val_y,
        'test_X': test_X,
        'test_y': test_y,
        'class_mapping': CLASSES
    }


def load_and_normalize_image(img_path):
    """Lädt ein Bild und normalisiert es auf Werte zwischen 0 und 1 (RGB)"""
    try:
        # Bild laden
        img = cv2.imread(img_path)

        if img is None:
            logger.error(f"Bild konnte nicht geladen werden: {img_path}")
            return np.zeros((224, 224, 3), dtype=np.float32)

        # Von BGR zu RGB konvertieren (OpenCV liest in BGR ein)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Normalisieren auf Werte zwischen 0 und 1
        img = img.astype(np.float32) / 255.0

        return img
    except Exception as e:
        logger.error(f"Fehler beim Laden des Bildes {img_path}: {e}")
        # Failsafe: leeres Bild zurückgeben
        return np.zeros((224, 224, 3), dtype=np.float32)


def save_as_npy(data_dict):
    """Speichert die Daten als NPY-Dateien"""
    logger.info("Speichere Daten als NPY-Dateien...")

    np.save(os.path.join(NPY_DIR, 'trainX.npy'), data_dict['train_X'])
    np.save(os.path.join(NPY_DIR, 'trainY.npy'), data_dict['train_y'])
    np.save(os.path.join(NPY_DIR, 'valX.npy'), data_dict['val_X'])
    np.save(os.path.join(NPY_DIR, 'valY.npy'), data_dict['val_y'])
    np.save(os.path.join(NPY_DIR, 'testX.npy'), data_dict['test_X'])
    np.save(os.path.join(NPY_DIR, 'testY.npy'), data_dict['test_y'])

    # Klassenzuordnung speichern
    class_mapping = np.array(data_dict['class_mapping'])
    np.save(os.path.join(NPY_DIR, 'class_mapping.npy'), class_mapping)

    # Speichere Textdatei mit Erklärung zur Klassenzuordnung
    with open(os.path.join(NPY_DIR, 'class_mapping.txt'), 'w') as f:
        f.write("Zuordnung von Klassenindizes zu Klassenbezeichnungen:\n\n")
        for idx, cls in enumerate(data_dict['class_mapping']):
            f.write(f"Index {idx}: {cls}\n")

        f.write("\nFür One-Hot-Encoded Labels bedeutet das:\n")
        for idx, cls in enumerate(data_dict['class_mapping']):
            one_hot = ['0'] * len(data_dict['class_mapping'])
            one_hot[idx] = '1'
            f.write(f"{cls}: [{', '.join(one_hot)}]\n")

    logger.info(f"NPY-Dateien gespeichert in {NPY_DIR}")

    # Dateigrößen protokollieren
    for file_name in ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy',
                      'class_mapping.npy']:
        file_path = os.path.join(NPY_DIR, file_name)
        file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
        logger.info(f"  - {file_name}: {file_size:.2f} MB")


def validate_data(data_dict):
    """Überprüft, ob die Daten korrekt aufgeteilt wurden"""
    logger.info("Validiere Datenaufteilung...")

    # Überprüfen der Shapes
    train_samples = data_dict['train_X'].shape[0]
    val_samples = data_dict['val_X'].shape[0]
    test_samples = data_dict['test_X'].shape[0]

    expected_train = TRAIN_IMAGES * len(CLASSES)
    expected_val = VAL_IMAGES * len(CLASSES)
    expected_test = TEST_IMAGES * len(CLASSES)

    logger.info(f"Train: {train_samples}/{expected_train} Bilder")
    logger.info(f"Val: {val_samples}/{expected_val} Bilder")
    logger.info(f"Test: {test_samples}/{expected_test} Bilder")

    # Überprüfen der Klassenverteilung
    train_labels = np.argmax(data_dict['train_y'], axis=1)
    val_labels = np.argmax(data_dict['val_y'], axis=1)
    test_labels = np.argmax(data_dict['test_y'], axis=1)

    logger.info("Klassenverteilung:")

    for idx, cls in enumerate(CLASSES):
        train_count = np.sum(train_labels == idx)
        val_count = np.sum(val_labels == idx)
        test_count = np.sum(test_labels == idx)

        logger.info(f"  - {cls}: Train={train_count}, Val={val_count}, Test={test_count}")

    # Überprüfen der Normalisierung
    min_val = np.min(data_dict['train_X'])
    max_val = np.max(data_dict['train_X'])
    logger.info(f"Wertebereich: Min={min_val}, Max={max_val}")

    if min_val < 0 or max_val > 1:
        logger.warning("WARNUNG: Normalisierung nicht im Bereich [0,1]!")
    else:
        logger.info("Normalisierung korrekt im Bereich [0,1]")


def display_random_samples(data_dict):
    """Zeigt zufällige Beispiele aus dem Datensatz an"""
    logger.info("Zeige zufällige Beispiele...")

    # Zwei zufällige Sets und Indizes wählen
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
        else:  # 'test'
            X = data_dict['test_X']
            y = data_dict['test_y']

        # Zufälliger Index
        idx = random.randint(0, len(X) - 1)

        # Bild und Label
        img = X[idx]
        label_idx = np.argmax(y[idx])
        label = data_dict['class_mapping'][label_idx]

        # Anzeigen
        plt.subplot(1, 2, i + 1)
        plt.imshow(img)
        plt.title(f"{set_name.capitalize()}-Set: {label}")
        plt.axis('off')

    # Speichern und anzeigen
    sample_img_path = os.path.join(NPY_DIR, 'sample_images.png')
    plt.savefig(sample_img_path)
    logger.info(f"Beispielbilder gespeichert unter: {sample_img_path}")

    plt.tight_layout()
    plt.show()


def verify_directory_structure():
    """Überprüft, ob die Verzeichnisstruktur korrekt erstellt wurde"""
    logger.info("Überprüfe Verzeichnisstruktur...")

    # Überprüfe Hauptverzeichnisse
    all_valid = True

    for dir_name in ['train', 'validate', 'test']:
        dir_path = os.path.join(OUTPUT_DIR, dir_name)
        if not os.path.exists(dir_path):
            logger.error(f"Verzeichnis {dir_path} existiert nicht!")
            all_valid = False
            continue

        # Zähle Bilder in jeder Klasse
        total_class_images = 0

        for class_name in CLASSES:
            class_dir = os.path.join(dir_path, class_name)
            if not os.path.exists(class_dir):
                logger.error(f"Klassenverzeichnis {class_dir} fehlt!")
                all_valid = False
                continue

            # Zähle Bilder
            image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            expected = TRAIN_IMAGES if dir_name == 'train' else VAL_IMAGES if dir_name == 'validate' else TEST_IMAGES

            if len(image_files) != expected:
                logger.error(f"{dir_name}/{class_name}: {len(image_files)} Bilder gefunden, {expected} erwartet!")
                all_valid = False
            else:
                logger.info(f"{dir_name}/{class_name}: {len(image_files)} Bilder ✓")

            total_class_images += len(image_files)

        logger.info(f"Gesamt {dir_name}: {total_class_images} Bilder")

    # Überprüfe NPY-Verzeichnis
    if not os.path.exists(NPY_DIR):
        logger.error(f"NPY-Verzeichnis {NPY_DIR} existiert nicht!")
        all_valid = False
    else:
        required_files = ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy',
                          'class_mapping.npy']
        for file_name in required_files:
            file_path = os.path.join(NPY_DIR, file_name)
            if not os.path.exists(file_path):
                logger.error(f"NPY-Datei {file_path} fehlt!")
                all_valid = False
            else:
                file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
                logger.info(f"{file_name}: {file_size:.2f} MB ✓")

    if all_valid:
        logger.info("Verzeichnisstruktur korrekt! ✓")
    else:
        logger.error("Probleme in der Verzeichnisstruktur gefunden! ✗")

    return all_valid


def main():
    """Hauptfunktion"""
    logger.info("=====================================================")
    logger.info("STARTE DATENVORBEREITUNG")
    logger.info("=====================================================")

    # Verzeichnisse erstellen
    create_directories()

    # Daten laden und aufteilen
    data_dict = load_and_split_data()

    # Validieren
    validate_data(data_dict)

    # Als NPY speichern
    save_as_npy(data_dict)

    # Verzeichnisstruktur verifizieren
    is_valid = verify_directory_structure()

    # Beispielbilder anzeigen
    display_random_samples(data_dict)

    if is_valid:
        logger.info("=====================================================")
        logger.info("DATENVORBEREITUNG ERFOLGREICH ABGESCHLOSSEN! ✓")
        logger.info("=====================================================")
        logger.info(f"NPY-Dateien: {NPY_DIR}")
        logger.info(f"Strukturierte Verzeichnisse: {OUTPUT_DIR}")
        logger.info(f"Train: {TRAIN_IMAGES} Bilder pro Klasse ({TRAIN_RATIO * 100:.0f}%)")
        logger.info(f"Validate: {VAL_IMAGES} Bilder pro Klasse ({VAL_RATIO * 100:.0f}%)")
        logger.info(f"Test: {TEST_IMAGES} Bilder pro Klasse ({TEST_RATIO * 100:.0f}%)")
        logger.info(f"Gesamtanzahl Klassen: {len(CLASSES)}")
        logger.info(f"Klassen: {', '.join(CLASSES)}")
        logger.info("=====================================================")
    else:
        logger.error("=====================================================")
        logger.error("FEHLER IN DER DATENVORBEREITUNG! ✗")
        logger.error("=====================================================")


if __name__ == "__main__":
    main()
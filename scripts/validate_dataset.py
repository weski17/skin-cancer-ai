"""Prüft den balancierten Datensatz und die ``.npy``-Dateien auf Vollständigkeit.

Geprüft werden CSV-Struktur, Labels, Bildanzahl, fehlende und zusätzliche Dateien,
Lesbarkeit der Bilder und die Länge der ``.npy``-Arrays. Exit-Code 0 bei Erfolg, sonst 1.

Achtung: Die Sollwerte stammen aus der ersten Datensatzversion (4081 Bilder für jede
Klasse). Beim aktuellen Stand mit 4881 Bildern für ``mel``, ``nv`` und ``bkl`` meldet
das Skript deshalb für diese Klassen einen Fehler.

Aufruf: ``python scripts/validate_dataset.py``
"""

import os
import pandas as pd
import cv2
import logging
import sys
import numpy as np
from pathlib import Path

import _bootstrap  # noqa: F401
from skin_cancer.paths import DATA_DIR as _DATA_ROOT

# Logging-Konfiguration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('dataset_validation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

# === PARAMETER ===
BASE_DATA_DIR = str(_DATA_ROOT)
DATASET_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
EXPECTED_COUNT = 4081  # Erwartete Anzahl von Bildern pro Klasse

# Bekannte Klassen
KNOWN_CLASSES = ['nv', 'mel', 'bkl', 'bcc', 'akiec', 'vasc', 'df']


def check_image_integrity(image_path):
    """Überprüft, ob ein Bild lesbar ist und eine minimale Größe hat"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return False, "Bild kann nicht gelesen werden"

        height, width, channels = img.shape
        if height < 10 or width < 10:
            return False, f"Bild zu klein: {width}x{height}"

        file_size = os.path.getsize(image_path)
        if file_size < 1000:  # Weniger als 1KB
            return False, f"Dateigröße zu klein: {file_size} Bytes"

        return True, "OK"
    except Exception as e:
        return False, f"Fehler: {str(e)}"


def validate_class_directory(class_dir, class_name):
    """Validiert ein Klassenverzeichnis"""
    logging.info(f"\n=== Validiere Klasse: {class_name} ===")

    if not os.path.exists(class_dir):
        logging.error(f"Verzeichnis existiert nicht: {class_dir}")
        return False

    # 1. Überprüfe CSV-Datei
    csv_path = os.path.join(os.path.dirname(class_dir), f"{class_name}_labels.csv")
    if not os.path.exists(csv_path):
        logging.error(f"CSV-Datei nicht gefunden: {csv_path}")
        return False

    try:
        df = pd.read_csv(csv_path)
        logging.info(f"CSV-Datei gelesen: {len(df)} Einträge")

        # Überprüfe Spalten
        required_columns = ["image_name", "label"]
        if not all(col in df.columns for col in required_columns):
            logging.error(
                f"CSV fehlen erforderliche Spalten. Gefunden: {df.columns.tolist()}, Erwartet: {required_columns}")
            return False

        # Prüfe Anzahl der Einträge
        if len(df) != EXPECTED_COUNT:
            logging.error(f"Falsche Anzahl von Einträgen in CSV: {len(df)}, erwartet: {EXPECTED_COUNT}")
            return False

        # Prüfe, ob alle Labels korrekt sind
        if not all(df["label"] == class_name):
            wrong_labels = df[df["label"] != class_name]
            logging.error(f"Falsche Labels gefunden: {wrong_labels['label'].unique().tolist()}")
            return False

    except Exception as e:
        logging.error(f"Fehler beim Lesen der CSV: {str(e)}")
        return False

    # 2. Überprüfe Bilder im Verzeichnis
    image_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    logging.info(f"Bilder im Verzeichnis gefunden: {len(image_files)}")

    if len(image_files) != EXPECTED_COUNT:
        logging.error(f"Falsche Anzahl von Bildern: {len(image_files)}, erwartet: {EXPECTED_COUNT}")
        return False

    # 3. Überprüfe, ob alle Bilder aus der CSV im Verzeichnis existieren
    missing_images = []
    for img_name in df["image_name"]:
        img_path = os.path.join(class_dir, img_name)
        if not os.path.exists(img_path):
            missing_images.append(img_name)

    if missing_images:
        logging.error(f"{len(missing_images)} Bilder aus CSV fehlen im Verzeichnis")
        logging.error(f"Erste 5 fehlende Bilder: {missing_images[:5]}")
        return False

    # 4. Überprüfe, ob alle Bilder im Verzeichnis in der CSV sind
    images_in_csv = set(df["image_name"])
    extra_images = []
    for img_name in image_files:
        if img_name not in images_in_csv:
            extra_images.append(img_name)

    if extra_images:
        logging.error(f"{len(extra_images)} Bilder im Verzeichnis sind nicht in der CSV")
        logging.error(f"Erste 5 zusätzliche Bilder: {extra_images[:5]}")
        return False

    # 5. Überprüfe die Integrität jedes Bildes
    bad_images = []
    for img_name in image_files:
        img_path = os.path.join(class_dir, img_name)
        is_valid, reason = check_image_integrity(img_path)
        if not is_valid:
            bad_images.append((img_name, reason))

    if bad_images:
        logging.error(f"{len(bad_images)} beschädigte oder problematische Bilder gefunden")
        logging.error(f"Erste 5 problematische Bilder: {bad_images[:5]}")
        return False

    logging.info(f"✅ Klasse {class_name} erfolgreich validiert!")
    return True


def main():
    """Validiert alle Klassenordner und meldet fehlende oder unerwartete Klassen."""
    logging.info(f"Start der Datensatzvalidierung: {DATASET_DIR}")

    if not os.path.exists(DATASET_DIR):
        logging.error(f"Datensatzverzeichnis existiert nicht: {DATASET_DIR}")
        return False

    # Überprüfe jede Klasse
    all_valid = True
    validated_classes = []

    # Finde alle Verzeichnisse (potentielle Klassen)
    for item in os.listdir(DATASET_DIR):
        class_dir = os.path.join(DATASET_DIR, item)
        if os.path.isdir(class_dir):
            validated_classes.append(item)
            class_valid = validate_class_directory(class_dir, item)
            if not class_valid:
                all_valid = False

    # Überprüfe, ob alle erwarteten Klassen vorhanden sind
    missing_classes = [cls for cls in KNOWN_CLASSES if cls not in validated_classes]
    if missing_classes:
        logging.error(f"Fehlende Klassen: {missing_classes}")
        all_valid = False

    # Überprüfe, ob es unerwartete Klassen gibt
    extra_classes = [cls for cls in validated_classes if cls not in KNOWN_CLASSES]
    if extra_classes:
        logging.warning(f"Unerwartete zusätzliche Klassen gefunden: {extra_classes}")

    # Gesamtergebnis
    if all_valid:
        logging.info("\n✅ DATENSATZ-VALIDIERUNG ERFOLGREICH!")
        logging.info(f"Alle {len(validated_classes)} Klassen wurden erfolgreich validiert.")
        logging.info(f"Jede Klasse hat genau {EXPECTED_COUNT} Bilder und zugehörige CSV-Einträge.")
    else:
        logging.error("\n❌ DATENSATZ-VALIDIERUNG FEHLGESCHLAGEN!")
        logging.error("Siehe oben für Details zu den aufgetretenen Problemen.")

    return all_valid


def validate_npy_data(npy_dir, expected_total=None):
    """Prüft, ob alle ``.npy``-Dateien existieren und X und Y je Split gleich lang sind.

    :param npy_dir: Ordner mit den ``.npy``-Dateien
    :param expected_total: erwartete Gesamtzahl, nur für die Prozentausgabe
    """
    logging.info(f"\n=== Prüfe NPY-Dateien im Verzeichnis: {npy_dir} ===")
    required_files = ['trainX.npy', 'trainY.npy', 'valX.npy', 'valY.npy', 'testX.npy', 'testY.npy']
    all_ok = True

    # 1. Existenzprüfung
    for fname in required_files:
        path = os.path.join(npy_dir, fname)
        if not os.path.exists(path):
            logging.error(f"❌ Datei fehlt: {fname}")
            all_ok = False

    if not all_ok:
        return False

    # 2. Lade Daten
    data = {f.split('.')[0]: np.load(os.path.join(npy_dir, f), mmap_mode='r') for f in required_files}

    # 3. Prüfungen
    sets = ['train', 'val', 'test']
    total_samples = 0
    for s in sets:
        X, Y = data[f"{s}X"], data[f"{s}Y"]
        total_samples += len(X)

        if len(X) != len(Y):
            logging.error(f"❌ {s.upper()}: Anzahl von X und Y stimmt nicht überein ({len(X)} vs {len(Y)})")
            all_ok = False
        else:
            logging.info(f"✅ {s.capitalize()}-Set: {len(X)} Samples")

    # 4. Verteilung prüfen (optional)
    if expected_total:
        logging.info(f"→ Erwartete Gesamtanzahl: {expected_total}")
        for s in sets:
            count = len(data[f"{s}X"])
            pct = (count / expected_total) * 100
            logging.info(f"{s.capitalize()}: {count} Samples ({pct:.1f}%)")

    return all_ok


if __name__ == "__main__":
    success = main()

    # → NPY-Validierung hinzufügen
    npy_dir = os.path.join(BASE_DATA_DIR, "model_data", "npy_files")
    npy_ok = validate_npy_data(npy_dir, expected_total=28567)  # 19999 + 4284 + 4284

    # → Kombiniere Ergebnisse
    all_ok = success and npy_ok

    # → Beende Programm mit entsprechendem Code
    exit(0 if all_ok else 1)
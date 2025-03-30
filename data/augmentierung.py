import os
import random
import shutil
import pandas as pd
import numpy as np
import cv2
import albumentations as A
import logging
import sys
import hashlib
from collections import defaultdict

# Logging-Konfiguration mit UTF-8 Encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('dataset_augmentation.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

# === PARAMETER ===
BASE_DATA_DIR = r"C:\Users\Wael\Desktop\Projekts\skin-cancer-ai\data"
DATA_DIR = os.path.join(BASE_DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(BASE_DATA_DIR, "balanced_4081_augmented")
TARGET_COUNT = 4081
METADATA_FILE = os.path.join(DATA_DIR, "HAM10000_metadata.csv")


# === DEBUGGING FUNKTIONEN ===
def get_full_image_path(image_id):
    """Sucht Bild rekursiv in allen Unterordnern"""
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

    logging.error(f"Bild nicht gefunden: {image_id}")
    return None


# === EINDEUTIGKEITSPRÜFUNG ===
def compute_image_hash(image):
    """Berechnet einen Hash für ein Bild, um Duplikate zu erkennen"""
    # Größe reduzieren für schnellere Verarbeitung und Robustheit
    resized = cv2.resize(image, (32, 32))
    # Konvertiere zu Graustufen für bessere Hash-Stabilität
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else resized
    # Verwende einen perceptual hash
    return hashlib.md5(gray.tobytes()).hexdigest()


class HashTracker:
    """Tracker für Bild-Hashes zur Sicherstellung der Eindeutigkeit"""

    def __init__(self):
        self.hashes = set()
        self.duplicate_count = 0

    def is_unique(self, image):
        """Prüft, ob ein Bild eindeutig ist basierend auf seinem Hash"""
        img_hash = compute_image_hash(image)
        if img_hash in self.hashes:
            self.duplicate_count += 1
            return False
        self.hashes.add(img_hash)
        return True

    def get_stats(self):
        """Gibt Statistiken zurück"""
        return {
            "unique_images": len(self.hashes),
            "duplicate_count": self.duplicate_count
        }


# === AUGMENTIERUNGSPIPES PRO KLASSE ===
def get_augmentation_pipeline_for_class(class_name):
    if class_name in ["mel", "nv", "bkl"]:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.6),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.MotionBlur(blur_limit=1, p=0.2),
            A.GaussianBlur(blur_limit=1, p=0.2),
            A.Compose([
                A.RandomScale(scale_limit=(0, 0.03), p=0.2),  # Vergrößert das Bild um bis zu 7%
                A.CenterCrop(height=224, width=224, p=1.0)  # Schneidet dann ein 224x224 Feld aus der Mitte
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
                A.RandomScale(scale_limit=(0, 0.02), p=0.2),  # Vergrößert das Bild um bis zu 7%
                A.CenterCrop(height=224, width=224, p=1.0)  # Schneidet dann ein 224x224 Feld aus der Mitte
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
                A.RandomScale(scale_limit=(0, 0.03), p=0.5),  # Vergrößert das Bild um bis zu 7%
                A.CenterCrop(height=224, width=224, p=1.0)  # Schneidet dann ein 224x224 Feld aus der Mitte
            ], p=0.2)
        ])
    else:
        return A.Compose([A.HorizontalFlip(p=1.0)])


# Erhöhte Varianz für Nachbereitung
def get_high_variance_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=30, p=0.8),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.3, hue=0.2, p=0.7),
    ])


# === CSV EINLESEN ===
try:
    df = pd.read_csv(METADATA_FILE)
    logging.info(f"Metadaten erfolgreich geladen: {METADATA_FILE}")
except Exception as e:
    logging.error(f"Fehler beim Laden der Metadaten: {e}")
    raise

# Pfad-Generierung mit Debugging
df['path'] = df['image_id'].apply(get_full_image_path)

# Überprüfe ungültige Pfade
invalid_paths = df[df['path'].isna()]
if len(invalid_paths) > 0:
    logging.warning(f"Anzahl ungültiger Bildpfade: {len(invalid_paths)}")
    logging.warning("Ungültige Bild-IDs:")
    logging.warning(invalid_paths['image_id'].tolist())

# Nur gültige Pfade behalten
df = df.dropna(subset=['path'])

# === VERARBEITUNG PRO KLASSE ===
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tracking für Gesamtstatistik
total_original_images = 0
total_augmented_images = 0
class_hash_trackers = {}

for label in df['dx'].unique():
    # Debug-Informationen
    logging.info(f"Verarbeite Klasse: {label}")

    # Hash-Tracker für diese Klasse initialisieren
    hash_tracker = HashTracker()
    class_hash_trackers[label] = hash_tracker

    class_df = df[df['dx'] == label]
    images = class_df['path'].tolist()
    current_count = len(images)
    total_original_images += current_count

    logging.info(f"Klasse '{label}': {current_count} Originalbilder gefunden")

    class_out_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(class_out_dir, exist_ok=True)
    final_records = []

    aug_pipeline = get_augmentation_pipeline_for_class(label)

    # Für Klassen mit MEHR als 4.081 Bildern: Zufällige Auswahl
    if current_count > TARGET_COUNT:
        selected_images = random.sample(images, TARGET_COUNT)
        for path in selected_images:
            dest = os.path.join(class_out_dir, os.path.basename(path))
            try:
                # Bild einlesen für Hash-Berechnung
                img = cv2.imread(path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Eindeutigkeitsprüfung
                if hash_tracker.is_unique(img_rgb):
                    shutil.copy(path, dest)
                    final_records.append([os.path.basename(dest), label])
                else:
                    logging.warning(f"Duplikat erkannt und übersprungen: {path}")
            except Exception as e:
                logging.error(f"Fehler beim Kopieren von {path}: {e}")
        logging.info(f"Klasse '{label}': Auf {len(final_records)} Bilder reduziert")
    else:
        # Original kopieren
        for path in images:
            dest = os.path.join(class_out_dir, os.path.basename(path))
            try:
                # Bild einlesen für Hash-Berechnung
                img = cv2.imread(path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Eindeutigkeitsprüfung
                if hash_tracker.is_unique(img_rgb):
                    shutil.copy(path, dest)
                    final_records.append([os.path.basename(dest), label])
                else:
                    logging.warning(f"Duplikat erkannt und übersprungen: {path}")
            except Exception as e:
                logging.error(f"Fehler beim Kopieren von {path}: {e}")

        # Augmentieren
        needed = TARGET_COUNT - len(final_records)
        logging.info(f"Augmentiere {needed} Bilder für Klasse '{label}'")
        augmented_count = 0
        max_attempts = needed * 5  # Maximale Anzahl an Versuchen

        # Stelle sicher, dass wir genau die richtige Anzahl von Bildern erhalten
        attempt_count = 0
        while augmented_count < needed and attempt_count < max_attempts:
            try:
                # Zufälliges Bild auswählen
                img_path = random.choice(images)

                # Bild laden und augmentieren
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Augmentierung mit erhöhter Varianz
                augmented = aug_pipeline(image=image)
                aug_img = augmented["image"]

                # Eindeutigkeitsprüfung
                if hash_tracker.is_unique(aug_img):
                    # Stelle sicher, dass der Dateiname eindeutig ist
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_aug_{random.randint(1000, 9999)}_{augmented_count}.jpg"
                    new_path = os.path.join(class_out_dir, new_name)

                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    final_records.append([new_name, label])
                    augmented_count += 1

                    # Feedback für längere Prozesse
                    if augmented_count % 100 == 0:
                        logging.info(f"  - {augmented_count}/{needed} Bilder augmentiert")
                else:
                    # Duplikat erkannt, neuen Versuch starten
                    logging.debug(f"Duplikat bei Augmentierung erkannt, neuer Versuch")

                attempt_count += 1

            except Exception as e:
                logging.error(f"Fehler bei Augmentierung für {label}: {e}")
                attempt_count += 1

        # Report über Duplikate
        hash_stats = hash_tracker.get_stats()
        logging.info(
            f"Eindeutigkeitsbericht für {label}: {hash_stats['unique_images']} eindeutige Bilder, {hash_stats['duplicate_count']} Duplikate erkannt")

        # Zusätzliche Überprüfung: Wenn wir nicht genug eindeutige Bilder erzeugen konnten
        if len(final_records) < TARGET_COUNT:
            logging.warning(
                f"Konnte nicht genug eindeutige Bilder für {label} erzeugen. Benötigt: {TARGET_COUNT}, Erzeugt: {len(final_records)}")

            # Letzter Ausweg: Weitere Augmentierung mit höherer Varianz
            logging.info("Versuche letzte Augmentierung mit höherer Varianz...")

            # Erhöhte Varianz-Pipeline
            high_variance_pipeline = get_high_variance_pipeline()

            # Weitere Versuche mit höherer Varianz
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

                    # Eindeutigkeitsprüfung deaktivieren für letzte Versuche
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_final_{random.randint(10000, 99999)}.jpg"
                    new_path = os.path.join(class_out_dir, new_name)

                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    final_records.append([new_name, label])

                    last_attempt_count += 1
                except Exception as e:
                    logging.error(f"Fehler bei finaler Augmentierung für {label}: {e}")
                    last_attempt_count += 1

        # Beschneiden, falls zu viele Bilder
        if len(final_records) > TARGET_COUNT:
            logging.info(f"Zuviele Bilder erzeugt, reduziere auf {TARGET_COUNT}")
            final_records = final_records[:TARGET_COUNT]

    # CSV speichern - hier die Änderung: Bildname statt vollständigem Pfad
    class_csv = os.path.join(OUTPUT_DIR, f"{label}_labels.csv")
    try:
        pd.DataFrame(final_records, columns=["image_name", "label"]).to_csv(class_csv, index=False)
        logging.info(f"CSV für {label} erfolgreich gespeichert")
    except Exception as e:
        logging.error(f"Fehler beim Speichern der CSV für {label}: {e}")

    # Überprüfung der Bildanzahl
    logging.info(f"Klasse '{label}': {len(final_records)} Bilder nach Verarbeitung")
    total_augmented_images += max(0, len(final_records) - current_count)


# === FINALE DATENVALIDIERUNG ===
def validate_dataset(output_dir, target_count):
    logging.info("\n🔍 FINALE DATENVALIDIERUNG:")
    total_valid = True

    # Überprüfung auf Klassenebene
    class_results = {}
    validation_details = {}

    for label in os.listdir(output_dir):
        label_path = os.path.join(output_dir, label)

        # Nur Verzeichnisse betrachten
        if not os.path.isdir(label_path):
            continue

        # Bilder zählen
        image_files = [f for f in os.listdir(label_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        csv_file = os.path.join(output_dir, f"{label}_labels.csv")

        # CSV-Datei überprüfen
        if not os.path.exists(csv_file):
            logging.error(f"Fehlende CSV für Klasse {label}")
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

        # Anzahl der Bilder überprüfen
        images_valid = len(image_files) == target_count
        if not images_valid:
            logging.error(f"{label}: Falsche Bildanzahl. Erwartet: {target_count}, Gefunden: {len(image_files)}")
            total_valid = False
        else:
            logging.info(f"{label}: {len(image_files)} Bilder korrekt")

        # CSV-Validierung
        csv_valid = True
        missing_images = []

        try:
            df = pd.read_csv(csv_file)
            csv_count = len(df)

            if csv_count != target_count:
                logging.error(f"{label}: CSV-Einträge stimmen nicht. Erwartet: {target_count}, Gefunden: {csv_count}")
                total_valid = False
                csv_valid = False

            # Überprüfen, ob alle Bilder existieren (im Klassenverzeichnis)
            missing_images = [img for img in df['image_name'] if not os.path.exists(os.path.join(label_path, img))]
            if missing_images:
                logging.error(f"{label}: {len(missing_images)} Bilder fehlen im Verzeichnis")
                total_valid = False
                csv_valid = False
                if len(missing_images) <= 10:
                    logging.error(f"Fehlende Bilder: {missing_images}")
        except Exception as e:
            logging.error(f"Fehler beim Lesen der CSV für {label}: {e}")
            total_valid = False
            csv_valid = False
            csv_count = 0

        # Eindeutigkeitsprüfung der finalen Bilder
        duplicate_found = False

        if images_valid and csv_valid:
            logging.info(f"Prüfe Eindeutigkeit für Klasse {label}...")
            unique_checker = HashTracker()

            for img_file in image_files:
                img_path = os.path.join(label_path, img_file)
                try:
                    img = cv2.imread(img_path)
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    if not unique_checker.is_unique(img_rgb):
                        logging.error(f"Duplikat gefunden in finalem Datensatz: {img_file}")
                        duplicate_found = True
                        if duplicate_found:
                            total_valid = False
                            break  # Bei erstem Duplikat abbrechen
                except Exception as e:
                    logging.error(f"Fehler beim Prüfen der Eindeutigkeit: {img_file}, {e}")

            if not duplicate_found:
                logging.info(f"Alle Bilder in Klasse {label} sind eindeutig!")

        class_results[label] = images_valid and csv_valid and not duplicate_found
        validation_details[label] = {
            "valid": class_results[label],
            "problem": "none" if class_results[label] else
            "duplicates" if duplicate_found else
            "missing_images" if missing_images else
            "count_mismatch" if not images_valid or not csv_valid else
            "unknown",
            "images_count": len(image_files),
            "csv_count": csv_count,
            "missing_images": missing_images
        }

    # Gesamtergebnis
    if total_valid:
        logging.info("✅ ALLE DATEN ERFOLGREICH VALIDIERT!")
    else:
        logging.error("❌ VALIDIERUNGSFEHLER GEFUNDEN!")
        # Detailliertes Ergebnis pro Klasse
        for label, result in class_results.items():
            status = "✅" if result else "❌"
            logging.info(f"{status} {label}")

    return total_valid, validation_details


# === NACHBESSERUNG FÜR KLASSEN MIT PROBLEMEN ===
def fix_missing_images(label, details, original_images):
    """Erzeugt fehlende Bilder für eine Klasse"""
    label_path = os.path.join(OUTPUT_DIR, label)
    csv_file = os.path.join(OUTPUT_DIR, f"{label}_labels.csv")

    if not os.path.exists(label_path) or not os.path.isdir(label_path):
        logging.error(f"Verzeichnis für Klasse {label} existiert nicht")
        return False

    # CSV laden
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        logging.error(f"Fehler beim Laden der CSV für {label}: {e}")
        return False

    # Bestehende Bilder ermitteln
    image_files = [f for f in os.listdir(label_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    # Anzahl fehlender Bilder berechnen
    missing_count = TARGET_COUNT - len(image_files)

    if missing_count <= 0:
        logging.info(f"Keine Bilder fehlen für Klasse {label}")
        return True

    logging.info(f"Erzeuge {missing_count} fehlende Bilder für Klasse {label}")

    # Verwende die Original-Quellbilder für diese Klasse
    source_images = original_images.get(label, [])

    if not source_images:
        # Verwende bestehende Bilder als Quelle
        source_images = [os.path.join(label_path, f) for f in image_files]

    if not source_images:
        logging.error(f"Keine Quellbilder für Augmentierung in Klasse {label}")
        return False

    # Hash-Tracker initialisieren mit bestehenden Bildern
    hash_tracker = HashTracker()
    for img_file in image_files:
        img_path = os.path.join(label_path, img_file)
        try:
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            hash_tracker.is_unique(img_rgb)  # Fügt Hash hinzu
        except Exception as e:
            logging.error(f"Fehler beim Hashen von {img_path}: {e}")

    # Hohe Varianz Pipeline für starke Augmentierung
    augmentation = get_high_variance_pipeline()

    # Neue Bilder erzeugen
    new_records = []
    generated_count = 0
    attempt_count = 0
    max_attempts = missing_count * 10

    while generated_count < missing_count and attempt_count < max_attempts:
        try:
            # Zufälliges Bild auswählen
            img_path = random.choice(source_images)

            # Bild laden
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Stärkere Augmentierung für mehr Vielfalt
                augmented = augmentation(image=img_rgb)
                aug_img = augmented["image"]

                # Eindeutigkeitsprüfung
                if hash_tracker.is_unique(aug_img):
                    # Neuer eindeutiger Dateiname
                    base_name = os.path.splitext(os.path.basename(img_path))[0]
                    new_name = f"{base_name}_fix_{random.randint(10000, 99999)}.jpg"
                    new_path = os.path.join(label_path, new_name)

                    # Speichern
                    cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    new_records.append({"image_name": new_name, "label": label})
                    generated_count += 1

                    if generated_count % 10 == 0:
                        logging.info(f"  - {generated_count}/{missing_count} fehlende Bilder erzeugt")
            else:
                logging.warning(f"Quellbild existiert nicht: {img_path}")

            attempt_count += 1

        except Exception as e:
            logging.error(f"Fehler bei Nachbesserung für {label}: {e}")
            attempt_count += 1

    if new_records:
        try:
            # CSV aktualisieren
            new_df = pd.DataFrame(new_records)
            updated_df = pd.concat([df, new_df], ignore_index=True)
            updated_df.to_csv(csv_file, index=False)

            logging.info(f"{len(new_records)} neue Bilder zur CSV hinzugefügt")

            # Überprüfen
            image_files = [f for f in os.listdir(label_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            logging.info(f"Aktuelle Bildanzahl: {len(image_files)}/{TARGET_COUNT}")

            return len(image_files) == TARGET_COUNT

        except Exception as e:
            logging.error(f"Fehler beim Aktualisieren der CSV: {e}")
            return False
    else:
        logging.error(f"Keine neuen Bilder für {label} erzeugt")
        return False


# Abschlussbericht und Validierung
logging.info("\n🏁 Zusammenfassung:")
logging.info(f"Gesamtzahl Originalbilder: {total_original_images}")
logging.info(f"Gesamtzahl augmentierter Bilder: {total_augmented_images}")
total_end_images = sum(len([f for f in os.listdir(os.path.join(OUTPUT_DIR, label))
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                       for label in os.listdir(OUTPUT_DIR)
                       if os.path.isdir(os.path.join(OUTPUT_DIR, label)))
logging.info(f"Gesamtzahl Endbilder: {total_end_images}")
logging.info(f"Zielanzahl pro Klasse: {TARGET_COUNT} Bilder")

# Eindeutigkeitsstatistik
logging.info("\n🔍 Eindeutigkeitsstatistik:")
for label, tracker in class_hash_trackers.items():
    stats = tracker.get_stats()
    logging.info(
        f"{label}: {stats['unique_images']} eindeutige Bilder, {stats['duplicate_count']} Duplikate erkannt und verhindert")

# Validierung aufrufen
validation_result, validation_details = validate_dataset(OUTPUT_DIR, TARGET_COUNT)

# Original-Bilder pro Klasse speichern für Nachbesserung
original_images_by_class = {}
for label in df['dx'].unique():
    original_images_by_class[label] = df[df['dx'] == label]['path'].tolist()

# Wenn Validierung fehlgeschlagen ist, Nachbesserung durchführen
if not validation_result:
    logging.info("\n🔧 STARTE NACHBESSERUNG FÜR PROBLEMATISCHE KLASSEN")
    fixed_classes = []

    for label, details in validation_details.items():
        if not details["valid"]:
            logging.info(f"Nachbesserung für Klasse {label} mit Problem: {details['problem']}")

            if details["images_count"] < TARGET_COUNT:
                # Fehlende Bilder erzeugen
                fixed = fix_missing_images(label, details, original_images_by_class)
                if fixed:
                    fixed_classes.append(label)
                    logging.info(f"✅ Klasse {label} erfolgreich nachgebessert")
                else:
                    logging.error(f"❌ Nachbesserung für Klasse {label} fehlgeschlagen")

    if fixed_classes:
        logging.info(f"Nachgebesserte Klassen: {', '.join(fixed_classes)}")

        # Erneute Validierung
        logging.info("\n🔍 ERNEUTE VALIDIERUNG NACH NACHBESSERUNG")
        final_validation, _ = validate_dataset(OUTPUT_DIR, TARGET_COUNT)

        if final_validation:
            logging.info("✅ ALLE DATEN ERFOLGREICH VALIDIERT NACH NACHBESSERUNG!")
        else:
            logging.warning("⚠️ Weiterhin Validierungsprobleme nach Nachbesserung")
    else:
        logging.warning("⚠️ Keine Klassen konnten nachgebessert werden")
else:
    logging.info("✅ Verarbeitung abgeschlossen: Alle Klassen wurden auf 4.081 eindeutige Bilder gebracht")
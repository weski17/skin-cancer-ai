import os
import random
import shutil
import pandas as pd
import numpy as np
import cv2
import albumentations as A
import logging
import sys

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


# === DEBUGING FUNKTIONEN ===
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


# === AUGMENTIERUNGSPIPES PRO KLASSE ===
def get_augmentation_pipeline_for_class(class_name):
    if class_name in ["mel", "nv", "bkl"]:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.MotionBlur(blur_limit=1, p=0.2),
            A.GaussianBlur(blur_limit=1, p=0.2),
        ])
    elif class_name in ["akiec", "bcc"]:
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.6),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.2, p=0.4),
            A.MotionBlur(blur_limit=1, p=0.2),
            A.GaussianBlur(blur_limit=1, p=0.3),
        ])
    elif class_name in ["df", "vasc"]:
        return A.Compose([
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.2, p=0.4),
            A.GaussianBlur(blur_limit=0, p=0.3),
        ])
    else:
        return A.Compose([A.HorizontalFlip(p=1.0)])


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

for label in df['dx'].unique():
    # Debug-Informationen
    logging.info(f"Verarbeite Klasse: {label}")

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
                shutil.copy(path, dest)
                # Nur Bildname und Label speichern
                final_records.append([os.path.basename(dest), label])
            except Exception as e:
                logging.error(f"Fehler beim Kopieren von {path}: {e}")
        logging.info(f"Klasse '{label}': Auf {TARGET_COUNT} Bilder reduziert")
    else:
        # Original kopieren
        for path in images:
            dest = os.path.join(class_out_dir, os.path.basename(path))
            try:
                shutil.copy(path, dest)
                # Nur Bildname und Label speichern
                final_records.append([os.path.basename(dest), label])
            except Exception as e:
                logging.error(f"Fehler beim Kopieren von {path}: {e}")

        # Augmentieren
        needed = TARGET_COUNT - current_count
        logging.info(f"Augmentiere {needed} Bilder für Klasse '{label}'")
        augmented_count = 0

        # Stelle sicher, dass wir genau die richtige Anzahl von Bildern erhalten
        used_images = set()
        while augmented_count < needed:
            try:
                # Wähle ein Bild aus, das noch nicht verwendet wurde
                possible_images = [p for p in images if p not in used_images]

                # Wenn alle Bilder bereits verwendet wurden, beginne von vorn
                if not possible_images:
                    used_images.clear()
                    possible_images = images

                img_path = random.choice(possible_images)
                used_images.add(img_path)

                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                augmented = aug_pipeline(image=image)
                aug_img = augmented["image"]

                # Stelle sicher, dass der Dateiname eindeutig ist
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                new_name = f"{base_name}_aug_{random.randint(1000, 9999)}_{augmented_count}.jpg"
                new_path = os.path.join(class_out_dir, new_name)

                cv2.imwrite(new_path, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                # Nur Bildname und Label speichern
                final_records.append([new_name, label])
                augmented_count += 1

                # Sicherheitsmechanismus gegen Endlosschleife
                if augmented_count >= 2 * needed:
                    logging.error(f"Abbruch: Konnte nicht genug Bilder für {label} augmentieren")
                    break

            except Exception as e:
                logging.error(f"Fehler bei Augmentierung für {label}: {e}")
                break

        # Zusätzliche Überprüfung und Korrektur der Bildanzahl
        while len(final_records) < TARGET_COUNT:
            # Kopiere ursprüngliche Bilder, wenn Augmentierung nicht ausreicht
            img_path = random.choice(images)
            extra_name = f"extra_{os.path.basename(img_path)}"
            dest = os.path.join(class_out_dir, extra_name)
            shutil.copy(img_path, dest)
            # Nur Bildname und Label speichern
            final_records.append([extra_name, label])

        # Beschneiden, falls zu viele Bilder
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
    total_augmented_images += (len(final_records) - current_count)


# === FINALE DATENVALIDIERUNG ===
def validate_dataset(output_dir, target_count):
    logging.info("\n🔍 FINALE DATENVALIDIERUNG:")
    total_valid = True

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
            continue

        # Anzahl der Bilder überprüfen
        if len(image_files) != target_count:
            logging.error(f"{label}: Falsche Bildanzahl. Erwartet: {target_count}, Gefunden: {len(image_files)}")
            total_valid = False
        else:
            logging.info(f"{label}: {len(image_files)} Bilder korrekt")

        # CSV-Validierung
        try:
            df = pd.read_csv(csv_file)
            if len(df) != target_count:
                logging.error(f"{label}: CSV-Einträge stimmen nicht. Erwartet: {target_count}, Gefunden: {len(df)}")
                total_valid = False

            # Überprüfen, ob alle Bilder existieren (im Klassenverzeichnis)
            missing_images = [img for img in df['image_name'] if not os.path.exists(os.path.join(label_path, img))]
            if missing_images:
                logging.error(f"{label}: {len(missing_images)} Bilder fehlen im Verzeichnis")
                total_valid = False
        except Exception as e:
            logging.error(f"Fehler beim Lesen der CSV für {label}: {e}")
            total_valid = False

    # Gesamtergebnis
    if total_valid:
        logging.info("✅ ALLE DATEN ERFOLGREICH VALIDIERT!")
    else:
        logging.error("❌ VALIDIERUNGSFEHLER GEFUNDEN!")

    return total_valid


# Abschlussbericht und Validierung
logging.info("\n🏁 Zusammenfassung:")
logging.info(f"Gesamtzahl Originalbilder: {total_original_images}")
logging.info(f"Gesamtzahl augmentierter Bilder: {total_augmented_images}")
logging.info(f"Gesamtzahl Endbilder: {total_original_images + total_augmented_images}")
logging.info(f"Pro Klasse: {TARGET_COUNT} Bilder")

# Validierung aufrufen
validation_result = validate_dataset(OUTPUT_DIR, TARGET_COUNT)

logging.info("✅ Verarbeitung abgeschlossen: Alle Klassen wurden auf 4.081 Bilder gebracht")
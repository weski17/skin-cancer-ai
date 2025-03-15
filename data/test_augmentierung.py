import os
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm
import pandas as pd  # Für CSV-Erstellung

# ========================
# Einstellungen
# ========================

INPUT_FOLDER = "C:\\Users\\Wael\\Desktop\\Projekts\\deepLerning\\data\\processed"  # Eingabeordner mit klassifizierten Bildern
OUTPUT_FOLDER = "data/Augmentiert/"  # Ausgabeordner für Original- und augmentierte Bilder

TARGET_SIZE = (224, 224)  # Einheitliche Größe für alle Bilder
TARGET_COUNT = 7000  # Anzahl der Bilder pro Klasse nach Augmentierung


# ========================
# Funktion zur Erstellung der Augmentierungspipeline
# ========================

def get_augmentation_pipeline_for_class(class_name):
    """
    Erstellt eine Augmentierungspipeline, die an die jeweilige Klasse angepasst ist.

    :param class_name: Name der Klasse
    :return: Albumentations-Pipeline mit Transformationsschritten
    """
    if class_name in ["mel", "nv", "bkl"]:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.1),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.MotionBlur(blur_limit=3, p=0.2),
            A.GaussianBlur(blur_limit=3, p=0.2),
            A.ElasticTransform(alpha=0.5, sigma=30, p=0.2),
        ])
    elif class_name in ["akiec", "bcc"]:
        return A.Compose([
            A.RandomRotate90(p=0.3),
            A.HorizontalFlip(p=0.6),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=20, p=0.1),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.2),
            A.MotionBlur(blur_limit=3, p=0.2),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        ])
    elif class_name in ["df", "vasc"]:
        return A.Compose([
            A.RandomRotate90(p=0.4),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=25, p=0.1),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.GaussNoise(var_limit=(20.0, 80.0), p=0.3),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        ])


# ========================
# Hauptprozess: Augmentierung und Speicherung
# ========================

for class_name in os.listdir(INPUT_FOLDER):
    """
    Iteriert durch alle Klassenordner, skaliert Originalbilder und generiert
    augmentierte Bilder, falls nicht genügend vorhanden sind.
    Speichert die Bilder und eine CSV-Datei mit den zugehörigen Labels.
    """

    class_path = os.path.join(INPUT_FOLDER, class_name)
    output_class_path = os.path.join(OUTPUT_FOLDER, class_name)

    if not os.path.isdir(class_path):  # Überspringt Nicht-Ordner
        continue

    os.makedirs(output_class_path, exist_ok=True)  # Erstellt das Ausgabe-Verzeichnis

    # Alle vorhandenen Bilder der Klasse laden
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    num_existing_images = len(images)
    num_needed = TARGET_COUNT - num_existing_images  # Berechnet, wie viele Bilder noch fehlen

    print(f"Verarbeite {class_name}: {num_existing_images} Bilder vorhanden, {num_needed} benötigt.")

    csv_records = []

    # 1. Skalieren und Speichern der Originalbilder
    for img_name in tqdm(images, desc=f"Skaliere ({class_name})"):
        img_path = os.path.join(class_path, img_name)
        image = cv2.imread(img_path)

        if image is None:  # Überspringt fehlerhafte Bilder
            continue

        image = cv2.resize(image, TARGET_SIZE)

        out_name = f"orig_{img_name}"  # Bezeichnung für Originalbilder
        out_path = os.path.join(output_class_path, out_name)
        cv2.imwrite(out_path, image)

        csv_records.append({"image_id": out_name, "label": class_name})  # Eintrag für CSV

    # 2. Augmentierung, falls nicht genügend Bilder vorhanden sind
    if num_needed > 0:
        print(f"Augmentiere {class_name}: {num_needed} neue Bilder.")
        augmentations = get_augmentation_pipeline_for_class(class_name)
        img_idx = 0

        while num_needed > 0:
            """
            Wählt bestehende Bilder aus, augmentiert sie und speichert sie im Ausgabeordner.
            """
            base_img_name = images[img_idx % num_existing_images]
            base_img_path = os.path.join(class_path, base_img_name)

            base_image = cv2.imread(base_img_path)
            if base_image is None:
                img_idx += 1
                continue

            base_image = cv2.resize(base_image, TARGET_SIZE)
            base_image = cv2.cvtColor(base_image, cv2.COLOR_BGR2RGB)  # Konvertierung für Albumentations

            augmented = augmentations(image=base_image)["image"]  # Augmentierung durchführen

            aug_img_name = f"aug_{num_needed}_{base_img_name}"  # Name für augmentierte Bilder
            out_path = os.path.join(output_class_path, aug_img_name)
            cv2.imwrite(out_path, cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))  # Zurück in BGR konvertieren

            csv_records.append({"image_id": aug_img_name, "label": class_name})

            num_needed -= 1
            img_idx += 1

    # 3. CSV-Datei speichern
    df = pd.DataFrame(csv_records, columns=["image_id", "label"])
    df.to_csv(os.path.join(output_class_path, f"{class_name}.csv"), index=False)
    print(f"CSV für {class_name} erstellt ({len(df)} Einträge).")

print("Augmentierung abgeschlossen. Alle Bilder gespeichert, CSV-Dateien erstellt.")

import os
import cv2
import numpy as np
import tensorflow as tf
import logging
from sklearn.preprocessing import LabelEncoder

# Logging einrichten
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Verzeichnisse für die Bilddaten
output_dir = "data"  # Hauptverzeichnis für train, validate, test
img_size = 224  # Zielgröße für die Bilder

# Klassen automatisch erkennen und sortieren (train-Verzeichnis als Referenz)
train_dir = os.path.join(output_dir, "train")
classes = sorted(os.listdir(train_dir))
num_classes = len(classes)
logging.info(f"Gefundene Klassen: {classes}")

# Label-Encoder erstellen und mit den Klassennamen trainieren
label_encoder = LabelEncoder()
label_encoder.fit(classes)  # Wandelt Klassennamen in numerische Werte um

# Speicherung der Bilder als `.npy`-Dateien
logging.info("Beginne mit dem Speichern der Daten als `.npy`-Dateien...")

for split in ["train", "validate", "test"]:
    image_list = []
    label_list = []

    for class_name in classes:
        class_path = os.path.join(output_dir, split, class_name)
        images = [f for f in os.listdir(class_path) if f.endswith(".jpg")]

        for img_name in images:
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)

            # Falls Bild nicht geladen werden kann, überspringen
            if img is None:
                logging.warning(f"Bild konnte nicht geladen werden: {img_path}")
                continue

            # Farbkonvertierung von BGR zu RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Resize auf 224x224 Pixel und Normalisierung auf Werte zwischen 0 und 1
            img = cv2.resize(img, (img_size, img_size))
            img = (img / 255.0).astype(np.float32)

            image_list.append(img)
            label_list.append(class_name)

    # Umwandlung in NumPy-Arrays
    image_array = np.array(image_list, dtype=np.float32)
    label_array = np.array(label_list)

    # Labels in numerische Werte umwandeln und One-Hot-Encoding anwenden
    label_array = label_encoder.transform(label_array)  # Klassennamen in Zahlen umwandeln
    label_array = tf.one_hot(label_array, depth=num_classes).numpy()  # One-Hot-Encoding

    # Speicherung der Daten als `.npy`
    np.save(f"{split}_X.npy", image_array)
    np.save(f"{split}_y.npy", label_array)

    logging.info(f"{split}_X.npy & {split}_y.npy gespeichert! ({image_array.shape[0]} Bilder)")

logging.info("Alle Daten wurden erfolgreich gespeichert! Jetzt kannst du das Modell trainieren.")

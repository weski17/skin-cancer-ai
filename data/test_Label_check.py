"""
 * Dieses Skript überprüft die Konsistenz der Bild-Label-Zuordnung in einem medizinischen Datensatz (HAM10000).
 * Es stellt sicher, dass nur Bilder mit passenden Labels und nur Labels mit vorhandenen Bildern genutzt werden.
 * Anschließend visualisiert es die Ergebnisse in einem Diagramm.
 *
 * Ablauf:
 * 1. Laden der Metadaten aus der CSV-Datei.
 * 2. Erfassen aller Bilddateien im angegebenen Verzeichnis.
 * 3. Ermittlung der folgenden Werte:
 *    - Anzahl der Bilder ohne Label.
 *    - Anzahl der Labels ohne Bild.
 *    - Anzahl der gültigen Bild-Label-Paare.
 * 4. Darstellung der Ergebnisse als Balkendiagramm.
 *
 * @author  Wael Eskeif
 * @version 1.0
 * @date    2025-02-13
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# Pfad zur CSV & Bilderordner
dataset_path = "images"  # Passe den Pfad an
csv_file = os.path.join(dataset_path, "HAM10000_metadataP.csv")

# Lade die CSV-Datei
df = pd.read_csv(csv_file)

# Liste aller Bilder im Ordner (nur .jpg-Dateien)
image_files = set(f.replace(".jpg", "") for f in os.listdir(dataset_path) if f.endswith(".jpg"))

# Anzahl der Bilder, die kein Label in der CSV haben
extra_images_count = sum(1 for img in image_files if img not in df["image_id"].values)

# Anzahl der Labels, die kein zugehöriges Bild haben
missing_images_count = len(df[~df["image_id"].isin(image_files)])

# Anzahl der übrig gebliebenen Bilder
remaining_images_count = len(image_files) - extra_images_count

# Daten für das Diagramm
labels = ["Bilder ohne Label", "Labels ohne Bild", "Übrig gebliebene Bilder"]
values = [extra_images_count, missing_images_count, remaining_images_count]

# Diagramm erstellen
plt.figure(figsize=(8, 6))
plt.bar(labels, values, color=["red", "orange", "green"])
plt.xlabel("Kategorie")
plt.ylabel("Anzahl der Bilder/Labels")
plt.ylim(0, max(values) + 50)

# Diagramm anzeigen
plt.show()
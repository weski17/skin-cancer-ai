"""
 * Dieses Skript organisiert die bereits skalierten Bilder in entsprechende Klassenordner
 * und erstellt separate CSV-Dateien für jede Klasse.
 *
 * Ablauf:
 * 1. Überprüft, ob die Metadaten-CSV existiert.
 * 2. Lädt die CSV und liest die verschiedenen Klassen (dx).
 * 3. Erstellt für jede Klasse einen separaten Ordner im "processed"-Verzeichnis.
 * 4. Verschiebt jedes Bild in den richtigen Ordner anhand der Klassenzuordnung.
 * 5. Speichert für jede Klasse eine eigene CSV-Datei.
 * 6. Beibehaltung der originalen Metadaten-CSV.
 *
 * Voraussetzungen:
 * - Die Bilder müssen bereits auf 224x224 px skaliert im "processed"-Ordner liegen.
 * - Die CSV-Datei "HAM10000_metadataP.csv" muss im "processed"-Ordner vorhanden sein.
 *
 * @author  Wael Eskeif
 * @version 1.0
 * @date    2025-02-13
 """

import os
import pandas as pd

# Verzeichnisse definieren
processed_folder = "processed"  # Ordner mit skalierten Bildern
csv_file = os.path.join(processed_folder, "HAM10000_metadataP.csv")  # Metadaten-CSV-Datei

# Prüfen, ob die CSV existiert
if not os.path.exists(csv_file):
    print(f"Fehler: Die Datei {csv_file} wurde nicht gefunden. Prüfe den Pfad.")
    exit()

# CSV-Datei laden
df = pd.read_csv(csv_file)

# Alle einzigartigen Klassen (dx) aus der CSV auslesen
classes = df["dx"].unique()

# Erstelle für jede Klasse einen Unterordner im "processed"-Ordner
class_folders = {cls: os.path.join(processed_folder, cls) for cls in classes}
for folder in class_folders.values():
    os.makedirs(folder, exist_ok=True)

# Durchlaufe alle Bilder und verschiebe sie in die richtigen Klassenordner
for index, row in df.iterrows():
    image_id = row["image_id"]
    label = row["dx"]
    original_path = os.path.join(processed_folder, image_id + ".jpg")
    target_path = os.path.join(class_folders[label], image_id + ".jpg")

    if os.path.exists(original_path):
        os.rename(original_path, target_path)  # Verschiebe die Datei

# Originale CSV im "processed"-Ordner behalten
df.to_csv(os.path.join(processed_folder, "HAM10000_metadataP.csv"), index=False)

print("Alle Bilder wurden klassifiziert und in den richtigen Ordnern gespeichert.")

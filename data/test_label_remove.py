"""
 * Bereinigt den HAM10000-Datensatz:
 * - Löscht Bilder ohne Label
 * - Entfernt Labels ohne passendes Bild aus der CSV
 * - Speichert die aktualisierte CSV
 *
 * Ablauf:
 * 1. CSV und Bilddateien laden
 * 2. Inkonsistenzen finden und entfernen
 * 3. Daten speichern
 *
 * Voraussetzungen:
 * - Bilder als .jpg im "images"-Ordner
 * - CSV-Datei im selben Verzeichnis
 *
 * @author  Wael Eskeif
 * @version 1.0
 * @date    2025-02-13
 """
import os
import pandas as pd

# Verzeichnisse anpassen
dataset_path = "images"  # Pfad zum Ordner mit Bildern
csv_file = os.path.join(dataset_path, "HAM10000_metadataP.csv")  # Original CSV-Datei

# Prüfe, ob die CSV existiert
if not os.path.exists(csv_file):
    print(f"Fehler: Datei {csv_file} nicht gefunden! Stelle sicher, dass der Pfad korrekt ist.")
    exit()

# Lade die Metadaten
df = pd.read_csv(csv_file)

# Alle vorhandenen Bilddateien auflisten (nur .jpg)
image_files = set(f.replace(".jpg", "") for f in os.listdir(dataset_path) if f.endswith(".jpg"))

# Entferne Labels aus der CSV, wenn das Bild fehlt
df = df[df["image_id"].isin(image_files)]

# Entferne Bilder, die nicht in der CSV sind
for img in image_files:
    if img not in df["image_id"].values:
        img_path = os.path.join(dataset_path, img + ".jpg")
        os.remove(img_path)  # Löscht das Bild

# Speichere die bereinigte CSV direkt zurück
df.to_csv(csv_file, index=False)

print("Bereinigung abgeschlossen! CSV und Bilder wurden aktualisiert.")

"""
 * Dieses Skript skaliert alle Bilder im "images"-Ordner auf eine feste Größe von 224x224 Pixel
 * und speichert sie im "processed"-Ordner.
 *
 * Ablauf:
 * 1. Überprüfen, ob der "processed"-Ordner existiert, falls nicht, wird er erstellt.
 * 2. Laden aller .jpg-Bilder aus dem "images"-Ordner.
 * 3. Skalierung der Bilder auf 224x224 Pixel.
 * 4. Speicherung der skalierten Bilder im "processed"-Ordner.
 *
 * Voraussetzungen:
 * - Der "images"-Ordner muss vorhanden sein und Bilder im JPG-Format enthalten.
 * - OpenCV (cv2) muss installiert sein.
 *
 * @author  Wael Eskeif
 * @version 1.0
 * @date    2024-02-13
 """
import os
import cv2

# Verzeichnisse definieren
input_folder = "images"  # Ordner mit Originalbildern
output_folder = "processed"  # Zielordner für bearbeitete Bilder

# Erstelle den Zielordner, falls nicht vorhanden
os.makedirs(output_folder, exist_ok=True)

# Neue Bildgröße (Breite, Höhe)
img_size = (224, 224)

# Durchlaufe alle Bilder im Eingangsordner
for filename in os.listdir(input_folder):
    if filename.endswith(".jpg"):  # Nur JPG-Dateien bearbeiten
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)  # Bild laden

        if img is not None:
            img_resized = cv2.resize(img, img_size)  # Bild auf 224x224 skalieren
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, img_resized)  # Skaliertes Bild speichern

print("Alle Bilder wurden erfolgreich skaliert und im Ordner 'processed' gespeichert.")

"""
 * Dieses Skript überprüft die Skalierung der Bilder im "processed"-Ordner.
 * Es stellt sicher, dass alle Bilder auf die erwartete Größe (224x224 px) skaliert wurden.
 * Das Ergebnis wird als Balkendiagramm dargestellt.
 *
 * Ablauf:
 * 1. Überprüfung, ob der "processed"-Ordner existiert.
 * 2. Durchlaufen aller .jpg-Dateien im Ordner.
 * 3. Vergleich der Bildgröße mit der erwarteten Größe (224x224).
 * 4. Zählen von korrekt und falsch skalierten Bildern.
 * 5. Visualisierung der Ergebnisse mit einem Balkendiagramm.
 *
 * Voraussetzungen:
 * - Der "processed"-Ordner muss existieren und skalierte Bilder enthalten.
 * - OpenCV (cv2) und Matplotlib müssen installiert sein.
 *
 * @author  Wael Eskeif
 * @version 1.0
 * @date    2025-02-13

"""
import os
import cv2
import matplotlib.pyplot as plt

# Verzeichnisse
processed_folder = "processed"

# Zähler für korrekt und falsch skalierte Bilder
correct_size_count = 0
incorrect_size_count = 0
total_images = 0

# Erwartete Bildgröße (Breite, Höhe)
expected_size = (224, 224)

# Überprüfe, ob der Ordner existiert
if not os.path.exists(processed_folder):
    print(f"Fehler: Verzeichnis '{processed_folder}' nicht gefunden.")
    exit()

# Überprüfe die Bildgrößen im Ordner
for filename in os.listdir(processed_folder):
    if filename.endswith(".jpg"):  # Nur JPG-Dateien prüfen
        img_path = os.path.join(processed_folder, filename)
        img = cv2.imread(img_path)

        if img is not None:
            total_images += 1
            height, width = img.shape[:2]

            if (width, height) == expected_size:
                correct_size_count += 1
            else:
                incorrect_size_count += 1

# Daten für das Diagramm
labels = ["Korrekt skaliert", "Falsch skaliert"]
values = [correct_size_count, incorrect_size_count]

# Diagramm erstellen
plt.figure(figsize=(8, 6))
plt.bar(labels, values, color=["green", "red"])
plt.xlabel("Skalierungsstatus")
plt.ylabel("Anzahl der Bilder")

# Diagramm anzeigen
plt.show()

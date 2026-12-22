# 📌 Vergleich von 10 CNN-Architekturen für das HAM10000-Projekt

| **Variante** | **Änderung** | **Vorteile** | **Nachteile** |
|-------------|-------------|-------------|--------------|
| **1️⃣ Baseline (5 Conv-Layer, 2 Dense-Layer)** | 5x (3x3 Conv), 2x Dense (512, 256) | ✅ Einfach & schnell zu trainieren  ✅ Gute Basis für Vergleich | ❌ Begrenzte Feature-Extraktion ❌ Könnte nicht genug für komplexe Hautläsionen sein |
| **2️⃣ Mehr Convolutional Layers (8 Conv-Layer)** | 8x (3x3 Conv), 2x Dense (512, 256) | ✅ Erfasst tiefere Merkmale ✅ Kann mehr Details aus Bildern lernen | ❌ Längere Trainingszeit ❌ Erhöhtes Overfitting-Risiko |
| **3️⃣ Größere Kernelgröße (5x5 statt 3x3)** | 5x (5x5 Conv), 2x Dense (512, 256) | ✅ Erfassen größere Strukturen ✅ Kann atypische Läsionen besser erkennen | ❌ Mehr Parameter (längeres Training) ❌ Eventuell nicht gut für feine Details |
| **4️⃣ Mehr Filter pro Convolutional Layer** | 5x (3x3 Conv, 64→128→256→512→1024), 2x Dense | ✅ Tiefere Merkmalsextraktion ✅ Bessere Unterscheidung ähnlicher Klassen | ❌ Sehr hohe Rechenlast ❌ Braucht starke GPU |
| **5️⃣ Batch Normalization nach jeder Conv-Schicht** | 5x (3x3 Conv + BatchNorm), 2x Dense | ✅ Stabilisierter Trainingsprozess ✅ Weniger Overfitting | ❌ Mehr Speicherverbrauch ❌ Leicht längere Trainingszeit |
| **6️⃣ Residual Connections (ResNet-ähnlich)** | 5x (3x3 Conv) + Skip Connections, 2x Dense | ✅ Verhindert Gradient Vanishing ✅ Kann sehr tiefe Netze stabil trainieren | ❌ Komplexere Implementierung ❌ Braucht viel Rechenpower |
| **7️⃣ Alternative Pooling-Strategie (Global Average Pooling statt MaxPooling)** | 5x (3x3 Conv), GlobalAvgPooling, 2x Dense | ✅ Reduziert Parameteranzahl ✅ Verhindert Overfitting | ❌ Weniger Flexibilität für kleinere Features ❌ Kann in kleinen Datensätzen weniger genau sein |
| **8️⃣ Mehr Fully Connected Layers (3 statt 2 Dense-Layer)** | 5x (3x3 Conv), 3x Dense (512, 256, 128) | ✅ Mehr Verarbeitungskapazität für komplexe Zusammenhänge ✅ Kann kleine Unterschiede besser erfassen | ❌ Erhöhtes Overfitting-Risiko ❌ Längere Trainingszeit |
| **9️⃣ Höheres Dropout (von 0.5 auf 0.6-0.7)** | 5x (3x3 Conv), 2x Dense (512, 256), Dropout 0.7 | ✅ Weniger Overfitting ✅ Mehr Generalisierung auf neue Daten | ❌ Kann Lernen verlangsamen ❌ Zu starkes Dropout kann Leistung verschlechtern |
| **🔟 Beste Kombination (BatchNorm + Dropout + Global Pooling)** | 5x (3x3 Conv + BatchNorm), GlobalAvgPooling, 3x Dense, Dropout 0.6 | ✅ Beste Balance zwischen Stabilität, Overfitting-Schutz & Genauigkeit ✅ Gut für große Datensätze (7.000 Bilder/Klasse) | ❌ Höchste Komplexität ❌ Braucht starke GPU für effizientes Training |

# Abkürzungen der Hautläsionen im HAM10000-Datensatz

| Abkürzung | Volle Bezeichnung                          |
|-----------|-------------------------------------------|
| **nv**    | Melanozytischer Nävus (Nävus)            |
| **mel**   | Melanom                                  |
| **bkl**   | Benigne Keratose                         |
| **bcc**   | Basalzellkarzinom                        |
| **akiec** | Aktinische Keratose / Karzinom in situ   |
| **vasc**  | Vaskuläre Läsion                         |
| **df**    | Dermatofibrom                            |                

 EfficientNet-B3 oder B4
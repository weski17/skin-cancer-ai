<div align="center">

<img src="assets/banner.svg" alt="Skin Cancer AI: CNNs für dermatoskopische Bilder von Hautläsionen. Studienprojekt, kein Medizinprodukt." width="100%">

# 🔬 Skin Cancer AI

**Wie weit kommt ein selbst gebautes CNN ohne Pretraining bei sieben Arten von Hautläsionen?**

Studienprojekt · Hochschule Bielefeld

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/data-HAM10000-6A5ACD)
![Data license](https://img.shields.io/badge/data%20license-CC%20BY--NC%204.0-lightgrey)
![Kein Medizinprodukt](https://img.shields.io/badge/kein-Medizinprodukt-C0392B)

[Idee](#-idee) · [Vorgehen](#-vorgehen) · [Ergebnisse](#-ergebnisse) · [Schnellstart](#-schnellstart) · [Struktur](#-projektstruktur) · [Dokumentation](#-dokumentation) · [Team](#-team)

</div>

> [!WARNING]
> **Kein Medizinprodukt.** Dieses Studienprojekt ist nicht klinisch validiert und darf nicht zur
> Diagnose oder Einschätzung von Hautveränderungen verwendet werden. Die Testergebnisse sind zudem
> durch [Data Leakage](docs/EVALUATION.md#3-überschneidung-von-training-und-test-data-leakage)
> deutlich zu optimistisch.

---

## 💡 Idee

Dermatoskopische Bilder von Hautläsionen sollen einer von **sieben Klassen** zugeordnet werden,
darunter Melanom, Basalzellkarzinom und gutartige Nävi. Statt ein vortrainiertes Netz anzupassen,
bauen wir die CNNs selbst und ändern Schritt für Schritt einzelne Bausteine: Aktivierung, Dropout,
Batch-Normalisierung, L2-Gewicht, Kernelgröße und Tiefe.

<p align="center">
  <code>akiec</code> · <code>bcc</code> · <code>bkl</code> · <code>df</code> · <code>mel</code> · <code>nv</code> · <code>vasc</code>
</p>

---

## 🧭 Vorgehen

<table>
<tr>
<td width="33%" valign="top">

### 1️⃣ Daten
**HAM10000** mit 10.015 Bildern, stark unausgewogen. Balanciert durch Augmentierung
(Albumentations) und Reduktion von `nv` auf **4.081 bis 4.881 Bilder je Klasse**, dann Aufteilung in
Training, Validierung und Test.

[Details](docs/DATA.md)

</td>
<td width="33%" valign="top">

### 2️⃣ Modell
Sequentielles CNN mit 5 bis 6 Conv-Layern in 3 Blöcken (eine Variante mit 4. Block), Eingabe
224×224×3, rund **26 Mio. Parameter** (Variante mit 4. Block: 13,3 Mio.).

[Details](docs/ARCHITECTURE.md)

</td>
<td width="33%" valign="top">

### 3️⃣ Experimente
**15 gespeicherte Läufe** mit Metriken, Abbildungen und TensorBoard-Events: erst
Aktivierungsfunktionen, dann Regularisierung und Tiefe.

[Details](docs/EXPERIMENTS.md)

</td>
</tr>
</table>

---

## 📊 Ergebnisse

> ⚠️ **84,9 %** der Testbilder stammen aus einem Originalbild, das auch im Training liegt, weil
> vor der Aufteilung augmentiert wurde. Die Zahlen beschreiben diesen Versuchsaufbau, **nicht** die
> Leistung auf neuen Patientinnen und Patienten.

Testsplit mit 4.288 Bildern, je ein Lauf:

| Modell | Test-Accuracy | Macro-F1 | Parameter |
|:--|--:|--:|--:|
| LeakyReLU, Dropout | 82,77 % | 82,81 % | 25,8 Mio. |
| + Batch-Norm | 83,00 % | 82,77 % | 25,8 Mio. |
| + L2 (1e-4) | 84,38 % | 84,41 % | 25,8 Mio. |
| + Dropout 0,35 / 0,6 | 84,75 % | 84,67 % | 25,8 Mio. |
| **+ 6. Conv-Layer** | **84,77 %** | **84,74 %** | 26,0 Mio. |
| Dropout 0,35 / 0,6 + 4. Block (256 Filter) und Dense 128 | 84,17 % | 84,15 % | **13,3 Mio.** |

Beim besten Lauf wird das Melanom nur zu **72,5 %** erkannt (Recall). Die besten Läufe liegen so
dicht beieinander, dass sich ohne mehrere Seeds keine Rangfolge ableiten lässt. Alle 15 Läufe:
[`results/summary.md`](results/summary.md).

<p align="center">
  <img src="results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/training_history.png" alt="Trainingsverlauf des besten Laufs: Accuracy und Loss für Training und Validierung" width="90%">
</p>

---

## 🚀 Schnellstart

Ergebnisse nachrechnen geht ohne Installation, nur mit Python:

```bash
git clone https://github.com/weski17/skin-cancer-ai.git && cd skin-cancer-ai
make summary     # Tabelle aller Läufe      → results/summary.md
make leakage     # Überschneidung der Daten → results/leakage.md
```

Neu trainieren (GPU empfohlen, viel Arbeitsspeicher nötig):

```bash
python3 -m venv .venv && source .venv/bin/activate
make setup       # Pakete installieren
# HAM10000 laden, Bilder auf 224×224 skalieren, nach data/processed/ legen
make data        # balancieren und augmentieren
make npy         # aufteilen und als .npy speichern
make train       # trainieren → runs/
```

Den Skalierungsschritt enthält der Code nicht. Details und bekannte Probleme:
[`docs/TECHNICAL.md`](docs/TECHNICAL.md).

---

## 🗂️ Projektstruktur

```
skin-cancer-ai/
├── assets/             🖼️  Banner
├── src/skin_cancer/    🧩 Pfade · Datengenerator · Modelle · Training
├── scripts/            ⚙️  augment_dataset · prepare_npy · validate_dataset · train ·
│                          check_leakage · summarize_results
├── data/               🗃️  Metadaten und Dateilisten (Bilder nicht versioniert)
├── docs/               📚 Daten · Architektur · Experimente · Auswertung · Technik
├── results/            📈 15 Läufe, Übersicht, Leakage-Bericht
└── archive/            🗄️  frühere Stände und Entwürfe
```

---

## 📚 Dokumentation

| Dokument | Inhalt |
|:--|:--|
| 🗃️ [**DATA.md**](docs/DATA.md) | HAM10000, Klassen, Balancierung, Augmentierung, Aufteilung |
| 🧱 [**ARCHITECTURE.md**](docs/ARCHITECTURE.md) | Grundgerüst, alle Varianten, Trainingseinstellungen |
| 🧪 [**EXPERIMENTS.md**](docs/EXPERIMENTS.md) | Alle Läufe und was sie (nicht) zeigen |
| 🔎 [**EVALUATION.md**](docs/EVALUATION.md) | Metriken je Klasse, Data Leakage, Grenzen |
| 🛠️ [**TECHNICAL.md**](docs/TECHNICAL.md) | Installation, Ablauf, Pfade, bekannte Probleme |

---

## 🔭 Nächste Schritte

1. Nach `lesion_id` gruppiert aufteilen, nur das Training augmentieren, neu trainieren.
2. Mehrere Seeds und gleiche Abbruchkriterien für alle Varianten.
3. Vergleich mit vortrainierten Netzen (z. B. EfficientNet).
4. Erklärbarkeit (Grad-CAM): Worauf im Bild stützt sich das Modell?

---

## 👥 Team

<table>
<tr>
<td align="center">
<b>Wael Eskeif</b><br>
<a href="https://github.com/weski17">@weski17</a>
</td>
</tr>
</table>

---

## 📄 Daten und Zitat

Datensatz: **HAM10000**, Lizenz [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T).

> Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
> multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
> [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

<div align="center">
<sub>Hochschule Bielefeld · Studienprojekt · kein Medizinprodukt</sub>
</div>

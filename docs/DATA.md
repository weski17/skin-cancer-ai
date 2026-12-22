# Daten und Augmentierung

## 1. Datensatz

**HAM10000** („Human Against Machine with 10000 training images") ist eine Sammlung
dermatoskopischer Bilder pigmentierter Hautläsionen. Im Repository liegen die Metadaten
([`data/processed/HAM10000_metadata.csv`](../data/processed/HAM10000_metadata.csv)) mit
**10.015 Bildern** von **7.470 Läsionen**. Die Bilder selbst sind nicht versioniert.

- **Lizenz:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (nur nicht-kommerzielle Nutzung, Namensnennung)
- **Bezug:** Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)
- **Zitat:** Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
  [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

## 2. Klassen

| Kürzel | Bedeutung | Originalbilder | Läsionen |
|:--|:--|--:|--:|
| `akiec` | Aktinische Keratose / intraepitheliales Karzinom | 327 | 228 |
| `bcc` | Basalzellkarzinom | 514 | 327 |
| `bkl` | Benigne Keratose-artige Läsion | 1.099 | 727 |
| `df` | Dermatofibrom | 115 | 73 |
| `mel` | Melanom | 1.113 | 614 |
| `nv` | Melanozytärer Nävus | 6.705 | 5.403 |
| `vasc` | Vaskuläre Läsion | 142 | 98 |

Die Rohverteilung ist stark unausgewogen: `nv` hat rund 58-mal so viele Bilder wie `df`.
Außerdem gibt es zu vielen Läsionen mehrere Aufnahmen (`lesion_id`).

## 3. Balancierung

[`scripts/augment_dataset.py`](../scripts/augment_dataset.py) bringt jede Klasse auf eine feste
Zielgröße: **4.881** für `mel`, `nv` und `bkl`, **4.081** für die übrigen. `nv` wird dazu zufällig
reduziert, alle anderen Klassen werden mit augmentierten Kopien aufgefüllt.

| Klasse | im balancierten Satz | davon Original | davon augmentiert |
|:--|--:|--:|--:|
| `akiec` | 4.081 | 327 | 3.754 |
| `bcc` | 4.081 | 514 | 3.567 |
| `bkl` | 4.881 | 1.099 | 3.782 |
| `df` | 4.081 | 115 | 3.966 |
| `mel` | 4.881 | 1.113 | 3.768 |
| `nv` | 4.881 | 4.881 | 0 |
| `vasc` | 4.081 | 142 | 3.939 |

Die Dateilisten stehen in `data/balanced_4081_augmented/<klasse>_labels.csv`. Augmentierte Bilder
heißen `<image_id>_aug_<zufallszahl>_<index>.jpg`.

### Augmentierungen (Albumentations)

Zahlen in Klammern sind Anwendungswahrscheinlichkeiten.

| Transformation | `mel`, `nv`, `bkl` | `akiec`, `bcc` | `df`, `vasc` |
|:--|:--|:--|:--|
| Horizontal spiegeln | 0,5 | 0,6 | 0,6 |
| Vertikal spiegeln | 0,3 | 0,3 | 0,3 |
| 90-Grad-Drehung | 0,6 | 0,5 | 0,5 |
| Helligkeit / Kontrast | ±0,1 / ±0,1 (0,3) | ±0,1 / ±0,2 (0,4) | ±0,1 / ±0,2 (0,4) |
| Motion Blur (`blur_limit=1`) | 0,2 | 0,2 | – |
| Gaussian Blur | `blur_limit=1` (0,2) | `blur_limit=1` (0,3) | `blur_limit=0` (0,3) |
| Skalierung + Center-Crop 224 (Block mit 0,2) | bis +3 % (0,2) | bis +2 % (0,2) | bis +3 % (0,5) |

Für `nv` ist die Pipeline ohne Wirkung, weil die Klasse nur reduziert wird. Doppelte Bilder werden
über einen MD5-Hash der auf 32x32 verkleinerten Graustufenversion aussortiert. Das erkennt nur
exakt gleiche Verkleinerungen, keine bloß sehr ähnlichen Bilder. Für den Fall, dass so nicht genug
Bilder entstehen, gibt es eine zweite, stärkere Pipeline.

## 4. Aufteilung

[`scripts/prepare_npy.py`](../scripts/prepare_npy.py) mischt je Klasse die Dateinamen
(Seed `42 + Klassenindex`), teilt sie auf, skaliert die Pixelwerte auf `[0, 1]` und speichert
`.npy`-Dateien.

| Klassen | Training | Validierung | Test |
|:--|--:|--:|--:|
| `mel`, `nv`, `bkl` (je) | 3.657 | 612 | 612 |
| `akiec`, `bcc`, `df`, `vasc` (je) | 2.856 | 612 | 613 |
| **gesamt** | **22.395** | **4.284** | **4.288** |

> ⚠️ Die Augmentierung passiert **vor** dieser Aufteilung. Varianten desselben Bildes liegen
> deshalb in Training und Test. Was das für die Ergebnisse bedeutet, steht in
> [`EVALUATION.md`](EVALUATION.md).

## 5. Zwei Datensatzversionen

Während des Projekts wurde der Datensatz einmal vergrößert. In Version 1 hatte jede Klasse 4.081
Bilder (4.291 Testbilder), in Version 2 bekamen `mel`, `nv` und `bkl` 800 zusätzliche Bilder
(4.288 Testbilder). Vier Läufe stammen aus Version 1, elf aus Version 2
(erkennbar an `support` in `model_results.json`). Die versionierten CSV-Dateien sind Version 2.

## 6. Nicht im Code enthalten: Skalierung auf 224x224

Das Modell erwartet 224x224 Pixel. `augment_dataset.py` und `prepare_npy.py` skalieren nicht, die
Bilder in `data/processed/` müssen also schon diese Größe haben. Ein früher Stand dieses Schritts
liegt nur in der Git-Historie: `git show 0d1c23c:data/test_skalieren.py`.

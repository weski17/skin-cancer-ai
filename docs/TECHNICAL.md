# Technische Dokumentation

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Die Paketversionen der ursprünglichen Trainingsumgebung sind nicht festgehalten, deshalb sind sie
nicht gepinnt. Trainiert wurde unter Windows mit WSL; laut ursprünglicher README auf einer
NVIDIA GTX 1060 mit 6 GB. Ein Lauf über 26 Epochen dauerte je nach Variante rund 50 bis
125 Minuten (`performance` in `model_results.json`).

## 2. Ablauf

| Schritt | Befehl | Ergebnis |
|:--|:--|:--|
| 0 | HAM10000 laden, Bilder auf 224×224 skalieren | `data/processed/*.jpg` (auch in Unterordnern) |
| 1 | `make data` | `data/balanced_4081_augmented/` |
| 2 | `make npy` | `data/model_data/npy_files/*.npy` |
| 3 | `make train` | `runs/<variante>/` |
| – | `make leakage`, `make summary` | `results/leakage.md`, `results/summary.md` (ohne TensorFlow) |

Schritt 0 ist nicht Teil des Codes, siehe [`DATA.md`](DATA.md#6-nicht-im-code-enthalten-skalierung-auf-224x224).

> Schritt 1 **überschreibt** die versionierten CSV-Dateien mit einer neuen Zufallsauswahl.
> Mit `git restore data/balanced_4081_augmented` kommt der dokumentierte Stand zurück.

## 3. Aufbau

```
src/skin_cancer/
  paths.py    Pfade relativ zum Repository
  data.py     DataGenerator (Memory-Mapping)
  models.py   CNN-Varianten und MODEL_DICT
  train.py    GPU-Setup, Training, Auswertung, Abbildungen
scripts/      Kommandozeilen-Einstiege
```

Umgebungsvariablen:

| Variable | Standard | Zweck |
|:--|:--|:--|
| `SKIN_CANCER_DATA_DIR` | `data/` | Datenordner |
| `SKIN_CANCER_RUNS_DIR` | `runs/` | Ausgabe neuer Läufe |

## 4. Bekannte Probleme

- `prepare_npy.py` meldet am Ende `FEHLER IN DER DATENVORBEREITUNG`, obwohl die `.npy`-Dateien
  gespeichert wurden: `verify_directory_structure` erwartet für alle Klassen 2.856 Trainingsbilder,
  `mel`, `nv` und `bkl` haben 3.657.
- `validate_dataset.py` erwartet noch 4.081 Bilder je Klasse und schlägt für `mel`, `nv`, `bkl` fehl.
- `prepare_npy.py` ersetzt nicht lesbare Bilder durch schwarze Bilder und protokolliert das nur.
- `prepare_npy.py` hält alle Bilder als `float32` gleichzeitig im Arbeitsspeicher. Bei 30.967
  Bildern zu 224×224×3 sind das rund 17 GiB, beim Umwandeln in Arrays zeitweise mehr.
- `augment_dataset.py` setzt keinen Zufalls-Seed.
- Die Ausgabeschicht läuft unter `mixed_float16`; Keras empfiehlt dafür `float32`.

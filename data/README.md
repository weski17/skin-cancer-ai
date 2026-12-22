# data/

| Pfad | Inhalt | versioniert |
|:--|:--|:--:|
| `processed/HAM10000_metadata.csv` | Metadaten aus HAM10000 | ✓ |
| `processed/<klasse>/<klasse>.csv` | Metadaten je Klasse | ✓ |
| `processed/**/*.jpg` | Bilder, 224×224 | – |
| `balanced_4081_augmented/<klasse>_labels.csv` | Dateilisten des balancierten Satzes | ✓ |
| `balanced_4081_augmented/<klasse>/` | Bilder des balancierten Satzes | – |
| `model_data/` | Splits und `.npy`-Dateien | nur `class_mapping.txt` |

Die Metadaten stammen aus **HAM10000** (Tschandl, Rosendahl & Kittler, Sci. Data 5, 180161, 2018,
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)) und stehen unter
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

# data/

| Path | Contents | versioned |
|:--|:--|:--:|
| `processed/HAM10000_metadata.csv` | metadata from HAM10000 | ✓ |
| `processed/<class>/<class>.csv` | metadata per class | ✓ |
| `processed/**/*.jpg` | images, 224×224 | – |
| `balanced_4081_augmented/<class>_labels.csv` | file lists of the balanced set | ✓ |
| `balanced_4081_augmented/<class>/` | images of the balanced set | – |
| `model_data/` | splits and `.npy` files | only `class_mapping.txt` |

The metadata comes from **HAM10000** (Tschandl, Rosendahl & Kittler, Sci. Data 5, 180161, 2018,
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)) and is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
The MIT licence of the code (see [`LICENSE`](../LICENSE)) does not apply to this data.

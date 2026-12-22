# Technical documentation

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The package versions of the original training environment were not recorded, so they are not
pinned. Training was done on Windows with WSL; according to the original README on an
NVIDIA GTX 1060 with 6 GB. A run of 26 epochs took about 50 to 125 minutes depending on the
variant (`performance` in `model_results.json`).

## 2. Workflow

| Step | Command | Result |
|:--|:--|:--|
| 0 | download HAM10000, resize images to 224×224 | `data/processed/*.jpg` (also in subfolders) |
| 1 | `make data` | `data/balanced_4081_augmented/` |
| 2 | `make npy` | `data/model_data/npy_files/*.npy` |
| 3 | `make train` | `runs/<variant>/` |
| – | `make leakage`, `make summary` | `results/leakage.md`, `results/summary.md` (without TensorFlow) |

Step 0 is not part of the code, see [`DATA.md`](DATA.md#6-not-included-in-the-code-scaling-to-224x224).

> Step 1 **overwrites** the versioned CSV files with a new random selection.
> `git restore data/balanced_4081_augmented` brings back the documented state.

## 3. Layout

```
src/skin_cancer/
  paths.py    paths relative to the repository
  data.py     DataGenerator (memory mapping)
  models.py   CNN variants and MODEL_DICT
  plotting.py figures of a run (house style)
  train.py    GPU setup, training, evaluation, figures
scripts/      command-line entry points
```

To redraw the figures of saved runs (no TensorFlow needed):

```bash
python3 scripts/plot_results.py results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2 --language de
```

The figures use Cormorant Garamond and DM Sans if the fonts are installed or their TTF files
are in `fonts/` (or `SKIN_CANCER_FONT_DIR`), otherwise DejaVu. The confusion matrix is only
redrawn for runs whose counts are stored (`model_results.json` or `confusion_matrix.json`).

Environment variables:

| Variable | Default | Purpose |
|:--|:--|:--|
| `SKIN_CANCER_DATA_DIR` | `data/` | data folder |
| `SKIN_CANCER_RUNS_DIR` | `runs/` | output of new runs |

## 4. Known issues

- `prepare_npy.py` reports `ERROR IN DATA PREPARATION` at the end although the `.npy` files were
  saved: `verify_directory_structure` expects 2,856 training images for all classes, but `mel`,
  `nv` and `bkl` have 3,657.
- `validate_dataset.py` still expects 4,081 images per class and fails for `mel`, `nv`, `bkl`.
- `prepare_npy.py` replaces unreadable images with black images and only logs this.
- `prepare_npy.py` holds all images in memory as `float32` at the same time. For 30,967 images of
  224×224×3 that is about 17 GiB, temporarily more while converting to arrays.
- `augment_dataset.py` does not set a random seed.
- The output layer runs under `mixed_float16`; Keras recommends `float32` for it.

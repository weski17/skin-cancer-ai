<div align="center">

<img src="docs/assets/banner.png" alt="Skin Cancer AI: CNNs for dermatoscopic images of skin lesions. Student project, not a medical device." width="100%">

# 🔬 Skin Cancer AI

**Hand-built CNNs for seven types of skin lesions, without pretraining**

Student project · Bielefeld University of Applied Sciences and Arts (HSBI)

[![CI](https://github.com/weski17/skin-cancer-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/weski17/skin-cancer-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/data-HAM10000-6A5ACD)
![License](https://img.shields.io/badge/code%20license-MIT-blue)
![Data license](https://img.shields.io/badge/data%20license-CC%20BY--NC%204.0-lightgrey)
![Runs](https://img.shields.io/badge/saved%20runs-15-informational)
![Not a medical device](https://img.shields.io/badge/not%20a-medical%20device-C0392B)

[Highlights](#-highlights) · [Results](#-results) · [Quickstart](#-quickstart) · [Structure](#-structure) · [Documentation](#-documentation) · [Team](#-team) · [Contributing](#-contributing) · [License](#-license) · [Citation](#-citation)

</div>

> [!WARNING]
> **Not a medical device.** This student project has not been clinically validated and must not be
> used to diagnose or assess skin changes. In addition, the test results are considerably too
> optimistic because of [data leakage](docs/EVALUATION.md#3-overlap-between-training-and-test-data-leakage).

---

## 💡 What is it about?

How far can a **hand-built CNN without pretraining** get on dermatoscopic images of skin lesions?
The images of **[HAM10000](https://doi.org/10.7910/DVN/DBW86T)** are to be assigned to one of
**seven classes**, including melanoma, basal cell carcinoma and benign nevi. Instead of adapting a
pretrained network, we build the CNNs ourselves and change individual building blocks step by step:
activation, dropout, batch normalization, L2 weight, kernel size and depth.

<p align="center">
  <code>akiec</code> · <code>bcc</code> · <code>bkl</code> · <code>df</code> · <code>mel</code> · <code>nv</code> · <code>vasc</code>
</p>

<p align="center">
  <img src="docs/assets/skin-cancer-ai-pipeline.png" alt="Pipeline: HAM10000 images are resized, augmented, split and used for training; results feed the summary and the leakage check" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart TB
    D[("HAM10000 · 10,015 images · 7 classes")] --> R["resize to 224×224<br/>(not part of the code)"]
    R --> A["<b>augment_dataset.py</b><br/>augment rare classes, reduce nv<br/>4,081 to 4,881 images per class"]
    A --> P["<b>prepare_npy.py</b><br/>split into train / validation / test<br/>after augmentation: source of the leakage"]
    P --> T["<b>train.py</b><br/>Keras CNN variants from models.py"]
    T --> E[("results/<br/>metrics · figures · TensorBoard")]
    E --> S["<b>summarize_results.py</b><br/>summary.md"]
    A -- "versioned CSV file lists" --> L["<b>check_leakage.py</b><br/>leakage.md"]
    classDef data fill:#4b5563,stroke:#374151,color:#ffffff
    classDef prep fill:#2a78d6,stroke:#1d5fb0,color:#ffffff
    classDef split fill:#eb6834,stroke:#c4511f,color:#ffffff
    classDef train fill:#1baf7a,stroke:#138a5f,color:#ffffff
    classDef manual fill:#9ca3af,stroke:#6b7280,color:#ffffff,stroke-dasharray:4 3
    classDef report fill:#1f2937,stroke:#111827,color:#ffffff
    class D,E data
    class A prep
    class P split
    class T train
    class R manual
    class S,L report
```

</details>

---

## ✨ Highlights

| | |
|:--|:--|
| 🧱 **Built from scratch** | Sequential Keras CNNs without pretrained weights, with about 26M parameters (13.3M for the variant with a 4th block). |
| 🧪 **15 saved runs** | Each with `model_results.json`, figures and TensorBoard events: first activation functions, then regularization and depth. |
| 🕵️ **Leakage measured, not hidden** | [`check_leakage.py`](scripts/check_leakage.py) rebuilds the split from the CSV files and counts how many test images are related to training images. |
| 🔁 **Reports from one command** | `make summary` and `make leakage` regenerate both reports with Python only; CI fails if they differ from the committed files. |
| 💾 **Large arrays, small memory** | The training data generator reads the `.npy` files with [memory mapping](src/skin_cancer/data.py). |
| 📝 **Limitations written down** | [Evaluation](docs/EVALUATION.md) and [known issues](docs/TECHNICAL.md#4-known-issues) state what the numbers do not show. |

---

## 📊 Results

> ⚠️ **84.9%** of the test images come from an original image that is also in the training set,
> because augmentation was applied before the split. The numbers describe this experimental setup,
> **not** the performance on new patients ([details](results/leakage.md)).

Test split with 4,288 images, one run each:

| Model | Test accuracy | Macro F1 | Parameters |
|:--|--:|--:|--:|
| LeakyReLU, dropout | 82.77% | 82.81% | 25.8M |
| + batch norm | 83.00% | 82.77% | 25.8M |
| + L2 (1e-4) | 84.38% | 84.41% | 25.8M |
| + dropout 0.35 / 0.6 | 84.75% | 84.67% | 25.8M |
| + 6th conv layer | 84.77% | 84.74% | 26.0M |
| Dropout 0.35 / 0.6 + 4th block (256 filters) and Dense 128 | 84.17% | 84.15% | 13.3M |

**Key findings**

- The best runs are so close together that no ranking can be derived without several seeds.
- The variant with a 4th block gets a similar result with about half the parameters.
- Melanoma is often confused with `bkl` and `nv`: in the run with 6 conv layers only **72.5%** of
  melanomas are detected (recall).
- The very low values (46% to 72%) all come from runs that stopped early (4 to 8 epochs), so they do
  not show that the change itself is bad.

<p align="center">
  <img src="results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/training_history.png" alt="Accuracy and loss for training and validation of the run with 6 conv layers" width="56%">
  &nbsp;
  <img src="results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/confusion_matrix.png" alt="Confusion matrix of the run with 6 conv layers on the test split" width="39%">
</p>
<p align="center"><sub>Run with 6 conv layers. Left: training history. Right: confusion matrix (axes: true vs. predicted class). Validation and test data are affected by the leakage.</sub></p>

All 15 runs: [summary](results/summary.md) · [Experiments](docs/EXPERIMENTS.md) ·
[Evaluation](docs/EVALUATION.md) · [Leakage report](results/leakage.md).

---

## 🚀 Quickstart

Recomputing the reports needs no installation, only Python 3.9 or newer:

```bash
git clone https://github.com/weski17/skin-cancer-ai.git && cd skin-cancer-ai
make summary     # table of all runs        → results/summary.md
make leakage     # overlap between the data → results/leakage.md
```

Retraining (GPU recommended, needs a lot of memory):

```bash
python3 -m venv .venv && source .venv/bin/activate
make setup       # install packages
# download HAM10000, resize images to 224×224, place them in data/processed/
make data        # balance and augment (overwrites the versioned CSV lists)
make npy         # split and save as .npy
make train       # train → runs/
```

| Goal | Command |
|:--|:--|
| Summarize all runs | `make summary` |
| Measure the overlap | `make leakage` |
| Syntax check | `make check` |
| Check the dataset (expects version 1) | `make validate` |
| Overview of all targets | `make help` |

The code does not include the resizing step. Details and known issues:
[`docs/TECHNICAL.md`](docs/TECHNICAL.md).

---

## 🐳 Docker

The image holds the Python environment and the code, but **not** the HAM10000 images. It is published with each version
from v1.1.0 on. Not a medical device.

```bash
docker run --rm ghcr.io/weski17/skin-cancer-ai:latest python scripts/check_leakage.py
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" ghcr.io/weski17/skin-cancer-ai:latest python scripts/train.py
```

Training needs the images prepared as in the quickstart. The image uses the CPU and the current TensorFlow release.

---

## 📁 Structure

```
skin-cancer-ai/
├── src/skin_cancer/   package: paths, data generator, models, training
├── scripts/           CLI: augment_dataset, prepare_npy, validate_dataset, train,
│                      check_leakage, summarize_results
├── data/              metadata and file lists (images not versioned)
├── results/           15 runs, overview, leakage report
├── docs/              data, architecture, experiments, evaluation, technical, banner
└── archive/           earlier versions and drafts, not maintained
```

---

## 📚 Documentation

| Document | Contents |
|:--|:--|
| [DATA.md](docs/DATA.md) | HAM10000, classes, balancing, augmentation, split |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Base architecture, all variants, training settings |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | All runs and what they do (not) show |
| [EVALUATION.md](docs/EVALUATION.md) | Per-class metrics, data leakage, limitations |
| [TECHNICAL.md](docs/TECHNICAL.md) | Installation, workflow, paths, known issues |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Commits, code and experiment rules |

**Next steps:** split grouped by `lesion_id` and augment the training set only, then retrain; use
several seeds and identical stopping criteria; compare with pretrained networks (e.g. EfficientNet);
add explainability (Grad-CAM).

---

## 👥 Team

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/weski17"><img src="https://github.com/weski17.png" width="90" alt=""><br><b>Wael Eskeif</b></a><br><sub>HSBI</sub></td>
  </tr>
</table>

---

## 🤝 Contributing

Contributions follow [`CONTRIBUTING.md`](CONTRIBUTING.md), in short:

- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:` …), small and focused.
- Shared code goes to `src/skin_cancer/`, scripts in `scripts/` are the command-line entry points.
- Before every push: `make check`, `make summary` and `make leakage` without unexpected changes.
- No images, model weights or credentials in the repository; numbers only from `results/`.

---

## 📄 License

- **Code:** [MIT](LICENSE) © 2025-2026 Wael Eskeif
- **Data:** HAM10000 (Tschandl et al., 2018) keeps its own licence,
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only,
  attribution required). The MIT licence does **not** cover the HAM10000 metadata and file lists in
  [`data/`](data/README.md) or material derived from the images. The images are not in the
  repository.

---

## 📖 Citation

Metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows “Cite this repository” for it). BibTeX:

```bibtex
@software{eskeif_2026_skin_cancer_ai,
  author  = {Eskeif, Wael},
  title   = {Skin Cancer AI: CNNs for dermatoscopic images of skin lesions},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/weski17/skin-cancer-ai},
  license = {MIT}
}
```

If you use the data, cite HAM10000:

> Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
> multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
> [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

---

## 🙏 Acknowledgements

Tschandl, Rosendahl and Kittler for **HAM10000**, and the projects behind **TensorFlow / Keras**,
**Albumentations**, **OpenCV**, **scikit-learn**, **NumPy**, **pandas**, **Matplotlib** and
**seaborn**.

<div align="center">
<sub>Bielefeld University of Applied Sciences and Arts · Student project · Not a medical device</sub>
</div>

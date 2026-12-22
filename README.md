<div align="center">

<img src="assets/banner.svg" alt="Skin Cancer AI: CNNs for dermatoscopic images of skin lesions. Student project, not a medical device." width="100%">

# 🔬 Skin Cancer AI

**How far can a hand-built CNN without pretraining get on seven types of skin lesions?**

Student project · Hochschule Bielefeld

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/data-HAM10000-6A5ACD)
![Data license](https://img.shields.io/badge/data%20license-CC%20BY--NC%204.0-lightgrey)
![Not a medical device](https://img.shields.io/badge/not%20a-medical%20device-C0392B)

[Idea](#-idea) · [Approach](#-approach) · [Results](#-results) · [Quick start](#-quick-start) · [Structure](#-project-structure) · [Documentation](#-documentation) · [Team](#-team)

</div>

> [!WARNING]
> **Not a medical device.** This student project has not been clinically validated and must not be
> used to diagnose or assess skin changes. In addition, the test results are considerably too
> optimistic because of [data leakage](docs/EVALUATION.md#3-overlap-between-training-and-test-data-leakage).

---

## 💡 Idea

Dermatoscopic images of skin lesions are to be assigned to one of **seven classes**, including
melanoma, basal cell carcinoma and benign nevi. Instead of adapting a pretrained network, we build
the CNNs ourselves and change individual building blocks step by step: activation, dropout, batch
normalization, L2 weight, kernel size and depth.

<p align="center">
  <code>akiec</code> · <code>bcc</code> · <code>bkl</code> · <code>df</code> · <code>mel</code> · <code>nv</code> · <code>vasc</code>
</p>

---

## 🧭 Approach

<table>
<tr>
<td width="33%" valign="top">

### 1️⃣ Data
**HAM10000** with 10,015 images, heavily imbalanced. Balanced through augmentation
(Albumentations) and reduction of `nv` to **4,081 to 4,881 images per class**, then split into
training, validation and test.

[Details](docs/DATA.md)

</td>
<td width="33%" valign="top">

### 2️⃣ Model
Sequential CNN with 5 to 6 conv layers in 3 blocks (one variant with a 4th block), input
224×224×3, about **26M parameters** (variant with 4th block: 13.3M).

[Details](docs/ARCHITECTURE.md)

</td>
<td width="33%" valign="top">

### 3️⃣ Experiments
**15 saved runs** with metrics, figures and TensorBoard events: first activation functions, then
regularization and depth.

[Details](docs/EXPERIMENTS.md)

</td>
</tr>
</table>

---

## 📊 Results

> ⚠️ **84.9%** of the test images come from an original image that is also in the training set,
> because augmentation was applied before the split. The numbers describe this experimental setup,
> **not** the performance on new patients.

Test split with 4,288 images, one run each:

| Model | Test accuracy | Macro F1 | Parameters |
|:--|--:|--:|--:|
| LeakyReLU, dropout | 82.77% | 82.81% | 25.8M |
| + batch norm | 83.00% | 82.77% | 25.8M |
| + L2 (1e-4) | 84.38% | 84.41% | 25.8M |
| + dropout 0.35 / 0.6 | 84.75% | 84.67% | 25.8M |
| **+ 6th conv layer** | **84.77%** | **84.74%** | 26.0M |
| Dropout 0.35 / 0.6 + 4th block (256 filters) and Dense 128 | 84.17% | 84.15% | **13.3M** |

In the best run, only **72.5%** of melanomas are detected (recall). The best runs are so close
together that no ranking can be derived without several seeds. All 15 runs:
[`results/summary.md`](results/summary.md).

<p align="center">
  <img src="results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/training_history.png" alt="Training history of the best run: accuracy and loss for training and validation" width="90%">
</p>

---

## 🚀 Quick start

Recomputing the results works without any installation, with Python only:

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
make data        # balance and augment
make npy         # split and save as .npy
make train       # train → runs/
```

The code does not include the resizing step. Details and known issues:
[`docs/TECHNICAL.md`](docs/TECHNICAL.md).

---

## 🗂️ Project structure

```
skin-cancer-ai/
├── assets/             🖼️  Banner
├── src/skin_cancer/    🧩 Paths · data generator · models · training
├── scripts/            ⚙️  augment_dataset · prepare_npy · validate_dataset · train ·
│                          check_leakage · summarize_results
├── data/               🗃️  Metadata and file lists (images not versioned)
├── docs/               📚 Data · architecture · experiments · evaluation · technical
├── results/            📈 15 runs, overview, leakage report
└── archive/            🗄️  Earlier versions and drafts
```

---

## 📚 Documentation

| Document | Contents |
|:--|:--|
| 🗃️ [**DATA.md**](docs/DATA.md) | HAM10000, classes, balancing, augmentation, split |
| 🧱 [**ARCHITECTURE.md**](docs/ARCHITECTURE.md) | Base architecture, all variants, training settings |
| 🧪 [**EXPERIMENTS.md**](docs/EXPERIMENTS.md) | All runs and what they do (not) show |
| 🔎 [**EVALUATION.md**](docs/EVALUATION.md) | Per-class metrics, data leakage, limitations |
| 🛠️ [**TECHNICAL.md**](docs/TECHNICAL.md) | Installation, workflow, paths, known issues |

---

## 🔭 Next steps

1. Split grouped by `lesion_id`, augment the training set only, retrain.
2. Several seeds and identical stopping criteria for all variants.
3. Comparison with pretrained networks (e.g. EfficientNet).
4. Explainability (Grad-CAM): which parts of the image does the model rely on?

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

## 📄 Data and citation

Dataset: **HAM10000**, license [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T).

> Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
> multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
> [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

<div align="center">
<sub>Hochschule Bielefeld · Student project · Not a medical device</sub>
</div>

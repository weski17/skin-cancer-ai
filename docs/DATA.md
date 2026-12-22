# Data and augmentation

## 1. Dataset

**HAM10000** ("Human Against Machine with 10000 training images") is a collection of dermatoscopic
images of pigmented skin lesions. The repository contains the metadata
([`data/processed/HAM10000_metadata.csv`](../data/processed/HAM10000_metadata.csv)) with
**10,015 images** of **7,470 lesions**. The images themselves are not versioned.

- **License:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only, attribution required)
- **Source:** Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)
- **Citation:** Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
  multi-source dermatoscopic images of common pigmented skin lesions.* Sci. Data 5, 180161 (2018).
  [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161)

## 2. Classes

| Code | Meaning | Original images | Lesions |
|:--|:--|--:|--:|
| `akiec` | Actinic keratosis / intraepithelial carcinoma | 327 | 228 |
| `bcc` | Basal cell carcinoma | 514 | 327 |
| `bkl` | Benign keratosis-like lesion | 1,099 | 727 |
| `df` | Dermatofibroma | 115 | 73 |
| `mel` | Melanoma | 1,113 | 614 |
| `nv` | Melanocytic nevus | 6,705 | 5,403 |
| `vasc` | Vascular lesion | 142 | 98 |

The raw distribution is heavily imbalanced: `nv` has about 58 times as many images as `df`.
There are also several shots of many lesions (`lesion_id`).

## 3. Balancing

[`scripts/augment_dataset.py`](../scripts/augment_dataset.py) brings every class to a fixed target
size: **4,881** for `mel`, `nv` and `bkl`, **4,081** for the others. To get there, `nv` is randomly
reduced and all other classes are filled up with augmented copies.

| Class | in the balanced set | of which original | of which augmented |
|:--|--:|--:|--:|
| `akiec` | 4,081 | 327 | 3,754 |
| `bcc` | 4,081 | 514 | 3,567 |
| `bkl` | 4,881 | 1,099 | 3,782 |
| `df` | 4,081 | 115 | 3,966 |
| `mel` | 4,881 | 1,113 | 3,768 |
| `nv` | 4,881 | 4,881 | 0 |
| `vasc` | 4,081 | 142 | 3,939 |

The file lists are in `data/balanced_4081_augmented/<class>_labels.csv`. Augmented images are
named `<image_id>_aug_<random_number>_<index>.jpg`.

### Augmentations (Albumentations)

Numbers in parentheses are application probabilities.

| Transformation | `mel`, `nv`, `bkl` | `akiec`, `bcc` | `df`, `vasc` |
|:--|:--|:--|:--|
| Horizontal flip | 0.5 | 0.6 | 0.6 |
| Vertical flip | 0.3 | 0.3 | 0.3 |
| 90-degree rotation | 0.6 | 0.5 | 0.5 |
| Brightness / contrast | ±0.1 / ±0.1 (0.3) | ±0.1 / ±0.2 (0.4) | ±0.1 / ±0.2 (0.4) |
| Motion blur (`blur_limit=1`) | 0.2 | 0.2 | – |
| Gaussian blur | `blur_limit=1` (0.2) | `blur_limit=1` (0.3) | `blur_limit=0` (0.3) |
| Scaling + center crop 224 (block with 0.2) | up to +3% (0.2) | up to +2% (0.2) | up to +3% (0.5) |

For `nv` the pipeline has no effect, because that class is only reduced. Duplicate images are
filtered out using an MD5 hash of the grayscale version downscaled to 32x32. This only detects
exactly identical downscaled versions, not merely very similar images. In case this does not
produce enough images, there is a second, stronger pipeline.

## 4. Split

[`scripts/prepare_npy.py`](../scripts/prepare_npy.py) shuffles the file names per class
(seed `42 + class index`), splits them, scales the pixel values to `[0, 1]` and saves `.npy` files.

| Classes | Training | Validation | Test |
|:--|--:|--:|--:|
| `mel`, `nv`, `bkl` (each) | 3,657 | 612 | 612 |
| `akiec`, `bcc`, `df`, `vasc` (each) | 2,856 | 612 | 613 |
| **total** | **22,395** | **4,284** | **4,288** |

> ⚠️ Augmentation happens **before** this split. Variants of the same image therefore end up in
> both training and test. What this means for the results is described in
> [`EVALUATION.md`](EVALUATION.md).

## 5. Two dataset versions

The dataset was enlarged once during the project. In version 1 every class had 4,081 images
(4,291 test images); in version 2, `mel`, `nv` and `bkl` received 800 additional images
(4,288 test images). Four runs come from version 1, eleven from version 2
(recognizable by `support` in `model_results.json`). The versioned CSV files are version 2.

## 6. Not included in the code: scaling to 224x224

The model expects 224x224 pixels. `augment_dataset.py` and `prepare_npy.py` do not resize, so the
images in `data/processed/` must already have this size. An early version of this step exists only
in the Git history: `git show 0d1c23c:data/test_skalieren.py`.

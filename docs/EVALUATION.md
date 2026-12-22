# Evaluation and limitations

## 1. Procedure

After training, the checkpoint with the highest `val_accuracy` is loaded and evaluated on the test
split: accuracy and loss, precision, recall and F1 per class, confusion matrix.

## 2. Best model per class

`create_leaky_relu_model_l2_batchnorm_D35_D6_v2`
([`model_results.json`](../results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/model_results.json)):

| Class | Precision | Recall | F1 | Test images |
|:--|--:|--:|--:|--:|
| `akiec` | 85.6% | 84.2% | 84.9% | 613 |
| `bcc` | 88.6% | 83.4% | 85.9% | 613 |
| `bkl` | 69.5% | 74.0% | 71.7% | 612 |
| `df` | 92.5% | 98.2% | 95.3% | 613 |
| `mel` | 76.6% | 72.5% | 74.5% | 612 |
| `nv` | 82.9% | 82.4% | 82.6% | 612 |
| `vasc` | 98.1% | 98.7% | 98.4% | 613 |

![Confusion matrix](../results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/confusion_matrix.png)

The classes confused most often are `mel`, `bkl` and `nv`: 88 of the 612 melanoma test images were
classified as `bkl` and 46 as `nv`. Even with the overlap described below, **more than one in four
melanomas went undetected**.

## 3. Overlap between training and test (data leakage)

Augmentation runs before the split, and the split knows neither the source image nor the lesion.
[`scripts/check_leakage.py`](../scripts/check_leakage.py) reconstructs the split from the CSV files
([`results/leakage.md`](../results/leakage.md)):

| Of 4,288 test images | Count | Share |
|:--|--:|--:|
| are augmented copies | 3,193 | 74.5% |
| have their original image (possibly augmented) in the training set | 3,639 | 84.9% |
| show a lesion that also occurs in the training set | 3,817 | 89.0% |
| share no lesion with the training set | 471 | 11.0% |

For `akiec`, `bcc`, `df` and `vasc` this applies to **every** test image. 466 of the 471
independent images belong to `nv`. A clean evaluation across all classes is therefore not possible
with this split.

**Consequences:**

- The reported accuracy measures to a large extent the recognition of known images, not the
  generalization to new patients. How large the gap is has not been measured.
- The high values for `df` and `vasc` (from only 115 and 142 original images respectively) are
  particularly uninformative.
- The validation data is affected in the same way, and therefore so is the choice of checkpoint.

**Fix (not yet implemented):** first split grouped by `lesion_id`, then augment only the training
part, leave validation and test unchanged, and retrain.

## 4. Further limitations

- **Not a medical device.** Not clinically validated, not suitable for diagnosis or decision
  support.
- One run per variant, no variance across seeds.
- Variants were compared on the same test split. The best test value is therefore additionally
  optimistic.
- Two dataset versions: series A and series B are not directly comparable.
- Different stopping criteria between the runs (see [`EXPERIMENTS.md`](EXPERIMENTS.md)).
- The test split is artificially balanced and does not reflect real-world frequencies.
- For variants with L2, the test loss includes the regularization term and is not comparable across
  variants.
- No external test set, no analysis by skin type, age or sex.

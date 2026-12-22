# Overlap between training and test

Generated with `python3 scripts/check_leakage.py` from the versioned CSV files.

| Class | Train | Val | Test | Test: augmented copy | Test: original also in training | Test: lesion also in training |
|:--|--:|--:|--:|--:|--:|--:|
| akiec | 2,856 | 612 | 613 | 554 | 613 | 613 |
| bcc | 2,856 | 612 | 613 | 519 | 613 | 613 |
| bkl | 3,657 | 612 | 612 | 458 | 594 | 609 |
| df | 2,856 | 612 | 613 | 596 | 613 | 613 |
| mel | 3,657 | 612 | 612 | 476 | 593 | 610 |
| nv | 3,657 | 612 | 612 | 0 | 0 | 146 |
| vasc | 2,856 | 612 | 613 | 590 | 613 | 613 |
| **total** | 22,395 | 4,284 | 4,288 | 3,193 | 3,639 | 3,817 |

- **84.9%** of the test images come from an original image that is also in the training set (possibly augmented).
- **89.0%** show a lesion that also occurs in the training set.
- Only **471** of 4,288 test images share no lesion with the training set.

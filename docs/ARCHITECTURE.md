# Modellarchitektur

Alle Modelle sind selbst definierte, sequentielle CNNs ohne vortrainierte Gewichte. Die
Definitionen stehen in [`src/skin_cancer/models.py`](../src/skin_cancer/models.py).

## 1. Grundgerüst

Eingabe 224×224×3, Ausgabe: Softmax über 7 Klassen.

```
Block 1:  2 × Conv 3×3, 32 Filter  → MaxPool 2×2 → Dropout     (112×112)
Block 2:  2 × Conv 3×3, 64 Filter  → MaxPool 2×2 → Dropout     (56×56)
Block 3:  1 × Conv 3×3, 128 Filter → MaxPool 2×2 → Dropout     (28×28)
Kopf:     Flatten → Dense 256 → Dropout → Dense 7 (Softmax)
```

Das Basismodell (`create_base_model`) hat **25.831.591 Parameter**. Davon liegen 25.690.368
(über 99 %) im ersten Dense-Layer, weil `Flatten` 28×28×128 = 100.352 Werte liefert.

## 2. Varianten

Ausgehend vom Grundgerüst wurden schrittweise Bausteine geändert:

| Funktion in `models.py` | Aktivierung | Batch-Norm | L2 | Dropout Conv / Dense | Besonderheit |
|:--|:--|:--:|:--:|:--:|:--|
| `create_base_model` | ReLU | – | – | 0,25 / 0,5 | Referenz |
| `create_leaky_relu_model` | LeakyReLU 0,1 | – | – | 0,25 / 0,5 | |
| `create_leaky_relu_model_005` | LeakyReLU 0,05 | – | – | 0,3 / 0,6 | |
| `create_leaky_relu_model_015` | LeakyReLU 0,15 | – | – | 0,3 / 0,6 | |
| `create_leaky_relu_model_dropout_custom` | LeakyReLU 0,1 | – | – | 0,3 / 0,6 | |
| `create_leaky_relu_model_dropout_batchnormalization` | LeakyReLU 0,1 | ✓ | – | 0,3 / 0,6 | |
| `create_leaky_relu_model_l2_batchnorm` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,3 / 0,6 | |
| `create_leaky_relu_model_l2_3_batchnorm` | LeakyReLU 0,1 | ✓ | 1e-3 | 0,3 / 0,6 | |
| `create_leaky_relu_model_l2_5_batchnorm` | LeakyReLU 0,1 | ✓ | 1e-5 | 0,3 / 0,6 | |
| `create_leaky_relu_model_l2_batchnorm_D4_D6` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,4 / 0,6 | kein gespeicherter Lauf |
| `create_leaky_relu_model_l2_batchnorm_D35_D6` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,6 | |
| `create_leaky_relu_model_l2_batchnorm_D35_Drop065` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,65 | |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_K5` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,6 | 5×5-Kernel |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_v2` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,6 | 2 Conv auch in Block 3 (6 Conv) |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,6 und 0,5 | zusätzlicher Dense 128 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3` | LeakyReLU 0,1 | ✓ | 1e-4 | 0,35 / 0,6 und 0,5 | zusätzlicher Block mit 256 Filtern, Dense 128 |

Der vierte Block halbiert die Feature Map noch einmal (14×14×256 = 50.176 Werte). Deshalb hat
diese Variante trotz mehr Schichten nur **13.317.543** Parameter.

## 3. Trainingseinstellungen

Stand des aktuellen Codes ([`src/skin_cancer/train.py`](../src/skin_cancer/train.py)):

| Einstellung | Wert |
|:--|:--|
| Optimizer / Loss | Adam (Keras-Standard) / kategorische Kreuzentropie |
| Batch-Größe / maximale Epochen | 32 / 26 |
| Seed | 42 (NumPy und TensorFlow) |
| Präzision / XLA | `mixed_float16` / `jit_compile=True` |
| `ModelCheckpoint` | beste `val_accuracy` |
| `EarlyStopping` | `val_loss`, Patience 4 |
| `ReduceLROnPlateau` | `val_loss`, Faktor 0,5, Patience 2, Minimum 1e-6 |

Die Callback-Einstellungen wurden während des Projekts geändert, siehe
[`EXPERIMENTS.md`](EXPERIMENTS.md#3-was-die-läufe-unterscheidet).

## 4. Nicht trainierte Entwürfe

[`archive/variant_models.py`](../archive/variant_models.py) enthält 16 weitere Architekturen
(u. a. ELU, Global Average Pooling, 512er-Filter), zu denen keine Ergebnisse gespeichert sind.
[`archive/train_skin_cancer_cnn.py`](../archive/train_skin_cancer_cnn.py) ist das erste, kleinere
Trainingsskript.

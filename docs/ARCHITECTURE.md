# Model architecture

All models are self-defined, sequential CNNs without pretrained weights. The definitions are in
[`src/skin_cancer/models.py`](../src/skin_cancer/models.py).

## 1. Base architecture

Input 224×224×3, output: softmax over 7 classes.

```
Block 1:  2 × Conv 3×3, 32 filters  → MaxPool 2×2 → Dropout     (112×112)
Block 2:  2 × Conv 3×3, 64 filters  → MaxPool 2×2 → Dropout     (56×56)
Block 3:  1 × Conv 3×3, 128 filters → MaxPool 2×2 → Dropout     (28×28)
Head:     Flatten → Dense 256 → Dropout → Dense 7 (softmax)
```

The base model (`create_base_model`) has **25,831,591 parameters**. 25,690,368 of them (over 99%)
are in the first dense layer, because `Flatten` yields 28×28×128 = 100,352 values.

## 2. Variants

Starting from the base architecture, building blocks were changed step by step:

| Function in `models.py` | Activation | Batch norm | L2 | Dropout conv / dense | Special feature |
|:--|:--|:--:|:--:|:--:|:--|
| `create_base_model` | ReLU | – | – | 0.25 / 0.5 | reference |
| `create_leaky_relu_model` | LeakyReLU 0.1 | – | – | 0.25 / 0.5 | |
| `create_leaky_relu_model_005` | LeakyReLU 0.05 | – | – | 0.3 / 0.6 | |
| `create_leaky_relu_model_015` | LeakyReLU 0.15 | – | – | 0.3 / 0.6 | |
| `create_leaky_relu_model_dropout_custom` | LeakyReLU 0.1 | – | – | 0.3 / 0.6 | |
| `create_leaky_relu_model_dropout_batchnormalization` | LeakyReLU 0.1 | ✓ | – | 0.3 / 0.6 | |
| `create_leaky_relu_model_l2_batchnorm` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.3 / 0.6 | |
| `create_leaky_relu_model_l2_3_batchnorm` | LeakyReLU 0.1 | ✓ | 1e-3 | 0.3 / 0.6 | |
| `create_leaky_relu_model_l2_5_batchnorm` | LeakyReLU 0.1 | ✓ | 1e-5 | 0.3 / 0.6 | |
| `create_leaky_relu_model_l2_batchnorm_D4_D6` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.4 / 0.6 | no saved run |
| `create_leaky_relu_model_l2_batchnorm_D35_D6` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.6 | |
| `create_leaky_relu_model_l2_batchnorm_D35_Drop065` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.65 | |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_K5` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.6 | 5×5 kernels |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_v2` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.6 | 2 conv layers in block 3 as well (6 conv) |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.6 and 0.5 | additional Dense 128 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3` | LeakyReLU 0.1 | ✓ | 1e-4 | 0.35 / 0.6 and 0.5 | additional block with 256 filters, Dense 128 |

The fourth block halves the feature map once more (14×14×256 = 50,176 values). That is why this
variant has only **13,317,543** parameters despite having more layers.

## 3. Training settings

As in the current code ([`src/skin_cancer/train.py`](../src/skin_cancer/train.py)):

| Setting | Value |
|:--|:--|
| Optimizer / loss | Adam (Keras default) / categorical cross-entropy |
| Batch size / maximum epochs | 32 / 26 |
| Seed | 42 (NumPy and TensorFlow) |
| Precision / XLA | `mixed_float16` / `jit_compile=True` |
| `ModelCheckpoint` | best `val_accuracy` |
| `EarlyStopping` | `val_loss`, patience 4 |
| `ReduceLROnPlateau` | `val_loss`, factor 0.5, patience 2, minimum 1e-6 |

The callback settings were changed during the project, see
[`EXPERIMENTS.md`](EXPERIMENTS.md#3-what-differs-between-the-runs).

## 4. Drafts that were not trained

[`archive/variant_models.py`](../archive/variant_models.py) contains 16 further architectures
(including ELU, global average pooling, 512 filters) for which no results are saved.
[`archive/train_skin_cancer_cnn.py`](../archive/train_skin_cancer_cnn.py) is the first, smaller
training script.

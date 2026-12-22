# Experimente

Jeder Ordner unter [`results/experiments/`](../results/experiments) ist ein Lauf mit
`model_results.json` (Architektur, Metriken je Epoche, Testergebnis), Abbildungen und
TensorBoard-Events. Die Gesamttabelle erzeugt `python3 scripts/summarize_results.py`:
[`results/summary.md`](../results/summary.md).

> ⚠️ Alle Zahlen sind durch die Überschneidung von Training und Test **zu optimistisch**
> (siehe [`EVALUATION.md`](EVALUATION.md)). Je Variante gibt es genau einen Lauf, Unterschiede
> unter wenigen Prozentpunkten sind deshalb nicht belastbar.

```bash
tensorboard --logdir results/experiments     # Kurven aller Läufe
```

## 1. Reihe A: Aktivierungsfunktion (Datensatz Version 1, 4.291 Testbilder)

| Ordner | Änderung | Test-Accuracy | Macro-F1 | Epochen |
|:--|:--|--:|--:|--:|
| `base_model` | ReLU, Dropout 0,25 / 0,5 | 79,49 % | 79,55 % | 26 |
| `leaky_relu_model` | LeakyReLU 0,1, Dropout 0,25 / 0,5 | 81,26 % | 81,24 % | 26 |
| `leaky_relu_005` | LeakyReLU 0,05, Dropout 0,3 / 0,6 | 79,96 % | 79,76 % | 25 |
| `leaky_relu_015` | LeakyReLU 0,15, Dropout 0,3 / 0,6 | 81,99 % | 81,91 % | 26 |

LeakyReLU lag bei gleichem Dropout knapp 2 Punkte vor ReLU. Die Läufe mit 0,05 und 0,15 haben
zusätzlich ein anderes Dropout als der Lauf mit 0,1, ein reiner Vergleich der Steigung ist das nur
zwischen 0,05 und 0,15.

## 2. Reihe B: Regularisierung und Tiefe (Datensatz Version 2, 4.288 Testbilder)

| Ordner | Änderung | Test-Accuracy | Macro-F1 | Epochen |
|:--|:--|--:|--:|--:|
| `leaky_relu_010_D3_D7` | LeakyReLU 0,1, Dropout 0,3 / 0,6 | 82,77 % | 82,81 % | 26 |
| `leaky_relu_010_D3_D7_batchNormalization` | + Batch-Norm | 83,00 % | 82,77 % | 18 |
| `leaky_relu_l2_1e3_batchnorm` | + L2 1e-3 | 45,97 % | 44,05 % | 4 |
| `leaky_relu_l2_1e4_batchnorm` | + L2 1e-4 | 84,38 % | 84,41 % | 26 |
| `leaky_relu_l2_1e5_batchnorm` | + L2 1e-5 | 72,34 % | 72,30 % | 8 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6` | Dropout 0,35 / 0,6 | 84,75 % | 84,67 % | 26 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Drop065` | Dense-Dropout 0,65 | 66,37 % | 65,49 % | 6 |
| `create_leaky_relu_model_l2_batchnorm_D35_K5_D6` | 5×5-Kernel | 83,72 % | 83,70 % | 26 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_v2` | 6 Conv-Layer | **84,77 %** | **84,74 %** | 26 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3` | zusätzlicher Dense 128 | 61,40 % | 60,45 % | 6 |
| `create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3` | + 256er-Block und Dense 128 | 84,17 % | 84,15 % | 26 |

### Beobachtungen

- Die fünf besten Läufe (83,72 % bis 84,77 %) liegen rund einen Punkt auseinander. Daraus lässt
  sich keine Rangfolge ableiten.
- Die Variante mit sechs Conv-Layern hat die höchste Test- und die höchste Validierungs-Accuracy
  (85,50 %), praktisch gleichauf mit der Fünf-Layer-Variante.
- 5×5-Kernel brachten gegenüber 3×3 keinen Vorteil und brauchten länger (ca. 124 statt 93 Minuten).
- Die Variante mit 256er-Block erreicht mit etwa halb so vielen Parametern ein ähnliches Ergebnis.

## 3. Was die Läufe unterscheidet

Die niedrigen Werte (46 %, 61 %, 66 %, 72 %) stammen **alle aus früh abgebrochenen Läufen**
(4 bis 8 Epochen). Sie zeigen nicht, dass die jeweilige Änderung schlecht ist.

`EarlyStopping` und Lernraten-Plateau wurden zwischen den Läufen verändert (siehe Git-Historie von
`model/main_experiment.py`). Aus den gespeicherten Verläufen ergibt sich:

| Läufe | Verhalten |
|:--|:--|
| Reihe A und `leaky_relu_010_D3_D7` | liefen 25 bis 26 Epochen, obwohl `val_loss` lange nicht mehr sank |
| `..._batchNormalization`, `l2_1e3`, `l2_1e5` | Abbruch 3 Epochen nach dem besten `val_loss` |
| `..._Drop065`, `..._Dense3` | Abbruch 4 Epochen nach dem besten `val_loss` |

Bei `Drop065`, `Dense3` und `l2_1e5` stieg die Validierungs-Accuracy kurz vor dem Abbruch noch
oder hatte ihren Bestwert erst wenige Epochen zuvor. Ein fairer Vergleich bräuchte gleiche
Einstellungen und Läufe bis zur Konvergenz.

## 4. Einen Lauf wiederholen

`scripts/train.py` trainiert die Einträge in `MODEL_DICT` (derzeit `..._Dense3` und
`..._Conv4_Dense3`). Für eine andere Variante dort einen Eintrag ergänzen:

```python
"create_leaky_relu_model_l2_batchnorm_D35_D6_v2": {
    "name": "create_leaky_relu_model_l2_batchnorm_D35_D6_v2",
    "description": "6 Conv-Layer, Batch-Norm, L2 1e-4, Dropout 0.35/0.6",
    "create_fn": create_leaky_relu_model_l2_batchnorm_D35_D6_v2,
},
```

Neue Läufe landen in `runs/` und überschreiben die versionierten Ergebnisse nicht. Exakt
reproduzieren lassen sich die alten Zahlen nicht: die Augmentierung ist nicht geseedet und die
Paketversionen der Trainingsumgebung sind nicht festgehalten.

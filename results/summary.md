# Ergebnisübersicht

Erzeugt mit `python3 scripts/summarize_results.py`. Je Variante ein Lauf.

## Datensatz Version 2 (mel, nv, bkl je 4881 Bilder, übrige Klassen 4081), 4288 Testbilder

| Ordner | Test-Accuracy | Macro-F1 | beste Val-Accuracy | Epochen | Parameter |
|:--|--:|--:|--:|--:|--:|
| [`create_leaky_relu_model_l2_batchnorm_D35_D6_v2`](experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/model_results.json) | 84,77 % | 84,74 % | 85,50 % | 26 | 25.981.991 |
| [`create_leaky_relu_model_l2_batchnorm_D35_D6`](experiments/create_leaky_relu_model_l2_batchnorm_D35_D6/model_results.json) | 84,75 % | 84,67 % | 84,90 % | 26 | 25.833.895 |
| [`leaky_relu_l2_1e4_batchnorm`](experiments/leaky_relu_l2_1e4_batchnorm/model_results.json) | 84,38 % | 84,41 % | 84,83 % | 26 | 25.833.895 |
| [`create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3`](experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_Conv4_Dense3/model_results.json) | 84,17 % | 84,15 % | 85,13 % | 26 | 13.317.543 |
| [`create_leaky_relu_model_l2_batchnorm_D35_K5_D6`](experiments/create_leaky_relu_model_l2_batchnorm_D35_K5_D6/model_results.json) | 83,72 % | 83,70 % | 84,90 % | 26 | 26.081.191 |
| [`leaky_relu_010_D3_D7_batchNormalization`](experiments/leaky_relu_010_D3_D7_batchNormalization/model_results.json) | 83,00 % | 82,77 % | 83,82 % | 18 | 25.833.895 |
| [`leaky_relu_010_D3_D7`](experiments/leaky_relu_010_D3_D7/model_results.json) | 82,77 % | 82,81 % | 83,50 % | 26 | 25.831.591 |
| [`leaky_relu_l2_1e5_batchnorm`](experiments/leaky_relu_l2_1e5_batchnorm/model_results.json) | 72,34 % | 72,30 % | 72,43 % | 8 | 25.833.895 |
| [`create_leaky_relu_model_l2_batchnorm_D35_D6_Drop065`](experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_Drop065/model_results.json) | 66,37 % | 65,49 % | 66,36 % | 6 | 25.833.895 |
| [`create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3`](experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_Dense3/model_results.json) | 61,40 % | 60,45 % | 61,06 % | 6 | 25.866.407 |
| [`leaky_relu_l2_1e3_batchnorm`](experiments/leaky_relu_l2_1e3_batchnorm/model_results.json) | 45,97 % | 44,05 % | 47,04 % | 4 | 25.833.895 |

## Datensatz Version 1 (4081 Bilder je Klasse), 4291 Testbilder

| Ordner | Test-Accuracy | Macro-F1 | beste Val-Accuracy | Epochen | Parameter |
|:--|--:|--:|--:|--:|--:|
| [`leaky_relu_015`](experiments/leaky_relu_015/model_results.json) | 81,99 % | 81,91 % | 80,88 % | 26 | 25.831.591 |
| [`leaky_relu_model`](experiments/leaky_relu_model/model_results.json) | 81,26 % | 81,24 % | 81,00 % | 26 | 25.831.591 |
| [`leaky_relu_005`](experiments/leaky_relu_005/model_results.json) | 79,96 % | 79,76 % | 80,88 % | 25 | 25.831.591 |
| [`base_model`](experiments/base_model/model_results.json) | 79,49 % | 79,55 % | 79,72 % | 26 | 25.831.591 |

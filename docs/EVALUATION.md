# Auswertung und Grenzen

## 1. Verfahren

Nach dem Training wird der Checkpoint mit der höchsten `val_accuracy` geladen und auf dem Testsplit
ausgewertet: Accuracy und Loss, Precision, Recall und F1 je Klasse, Konfusionsmatrix.

## 2. Bestes Modell je Klasse

`create_leaky_relu_model_l2_batchnorm_D35_D6_v2`
([`model_results.json`](../results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/model_results.json)):

| Klasse | Precision | Recall | F1 | Testbilder |
|:--|--:|--:|--:|--:|
| `akiec` | 85,6 % | 84,2 % | 84,9 % | 613 |
| `bcc` | 88,6 % | 83,4 % | 85,9 % | 613 |
| `bkl` | 69,5 % | 74,0 % | 71,7 % | 612 |
| `df` | 92,5 % | 98,2 % | 95,3 % | 613 |
| `mel` | 76,6 % | 72,5 % | 74,5 % | 612 |
| `nv` | 82,9 % | 82,4 % | 82,6 % | 612 |
| `vasc` | 98,1 % | 98,7 % | 98,4 % | 613 |

![Konfusionsmatrix](../results/experiments/create_leaky_relu_model_l2_batchnorm_D35_D6_v2/viz/confusion_matrix.png)

Am häufigsten verwechselt werden `mel`, `bkl` und `nv`: 88 der 612 Melanom-Testbilder wurden als
`bkl` und 46 als `nv` eingeordnet. Selbst mit der unten beschriebenen Überschneidung blieb damit
**gut jedes vierte Melanom unerkannt**.

## 3. Überschneidung von Training und Test (Data Leakage)

Die Augmentierung läuft vor der Aufteilung, und die Aufteilung kennt weder Ursprungsbild noch
Läsion. [`scripts/check_leakage.py`](../scripts/check_leakage.py) rekonstruiert die Aufteilung aus
den CSV-Dateien ([`results/leakage.md`](../results/leakage.md)):

| Von 4.288 Testbildern | Anzahl | Anteil |
|:--|--:|--:|
| sind augmentierte Kopien | 3.193 | 74,5 % |
| haben ihr Originalbild (ggf. augmentiert) im Training | 3.639 | 84,9 % |
| zeigen eine Läsion, die auch im Training vorkommt | 3.817 | 89,0 % |
| haben keine Läsion mit dem Training gemeinsam | 471 | 11,0 % |

Bei `akiec`, `bcc`, `df` und `vasc` gilt das für **jedes** Testbild. Von den 471 unabhängigen
Bildern gehören 466 zu `nv`. Eine saubere Auswertung über alle Klassen ist mit dieser Aufteilung
also nicht möglich.

**Folgen:**

- Die berichtete Accuracy misst zu großen Teilen das Wiedererkennen bekannter Bilder, nicht die
  Verallgemeinerung auf neue Patientinnen und Patienten. Wie groß der Abstand ist, wurde nicht
  gemessen.
- Die hohen Werte für `df` und `vasc` (aus nur 115 bzw. 142 Originalbildern) sind besonders
  wenig aussagekräftig.
- Die Validierungsdaten sind genauso betroffen, also auch die Wahl des Checkpoints.

**Behebung (noch nicht umgesetzt):** erst nach `lesion_id` gruppiert aufteilen, dann nur den
Trainingsteil augmentieren, Validierung und Test unverändert lassen, anschließend neu trainieren.

## 4. Weitere Grenzen

- **Kein Medizinprodukt.** Nicht klinisch validiert, nicht zur Diagnose oder Entscheidungshilfe
  geeignet.
- Ein Lauf je Variante, keine Streuung über Seeds.
- Varianten wurden am selben Testsplit verglichen. Der beste Testwert ist daher zusätzlich
  optimistisch.
- Zwei Datensatzversionen: Reihe A und Reihe B sind nicht direkt vergleichbar.
- Unterschiedliche Abbruchkriterien zwischen den Läufen (siehe [`EXPERIMENTS.md`](EXPERIMENTS.md)).
- Der Testsplit ist künstlich balanciert und entspricht nicht der Häufigkeit in der Praxis.
- Test-Loss enthält bei Varianten mit L2 den Regularisierungsterm und ist zwischen Varianten nicht
  vergleichbar.
- Keine externe Testmenge, keine Analyse nach Hauttyp, Alter oder Geschlecht.

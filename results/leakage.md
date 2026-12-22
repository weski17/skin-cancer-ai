# Überschneidung zwischen Training und Test

Erzeugt mit `python3 scripts/check_leakage.py` aus den versionierten CSV-Dateien.

| Klasse | Train | Val | Test | Test: augmentierte Kopie | Test: Original auch im Training | Test: Läsion auch im Training |
|:--|--:|--:|--:|--:|--:|--:|
| akiec | 2856 | 612 | 613 | 554 | 613 | 613 |
| bcc | 2856 | 612 | 613 | 519 | 613 | 613 |
| bkl | 3657 | 612 | 612 | 458 | 594 | 609 |
| df | 2856 | 612 | 613 | 596 | 613 | 613 |
| mel | 3657 | 612 | 612 | 476 | 593 | 610 |
| nv | 3657 | 612 | 612 | 0 | 0 | 146 |
| vasc | 2856 | 612 | 613 | 590 | 613 | 613 |
| **gesamt** | 22395 | 4284 | 4288 | 3193 | 3639 | 3817 |

- **84,9 %** der Testbilder stammen aus einem Originalbild, das (ggf. augmentiert) auch im Training liegt.
- **89,0 %** zeigen eine Läsion, die auch im Training vorkommt.
- Nur **471** von 4288 Testbildern haben keine Läsion mit dem Training gemeinsam.

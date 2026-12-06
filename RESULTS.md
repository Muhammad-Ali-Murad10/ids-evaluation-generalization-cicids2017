# Experimental results — CIC-IDS2017

**Model:** LightGBM (CPU, 50 boosting rounds). **Dataset:** CIC-IDS2017. **Recorded seed:** 42.

## Binary classification

| Evaluation | ROC-AUC | Average precision | Train rows | Test rows |
|---|---:|---:|---:|---:|
| Random group-disjoint split | 0.999930 | 0.999680 | 2,276,208 | 554,535 |
| Feature ablation (same split) | 0.999538 | 0.998099 | 2,276,208 | 554,535 |
| Cross-day comparison | 0.516964 | 0.594450 | 1,668,530 | 1,092,754 |

For the cross-day experiment, the model was trained on Monday–Wednesday and evaluated on Thursday–Friday. The available attack types also changed. This is a **combined day and attack-distribution shift**, not evidence that time alone caused the difference.

Feature ablation removes `Destination Port` and `Init_Win_bytes_forward` (76 features remain). The result only measures the effect of removing these two features under this split.

## Leave-one-attack-out evaluation

| Withheld attack | Test attack events | ROC-AUC | Average precision |
|---|---:|---:|---:|
| Bot | 1,966 | 0.731528 | 0.009157 |
| DDoS | 128,027 | 0.836339 | 0.767918 |
| DoS GoldenEye | 10,293 | 0.998606 | 0.934366 |
| DoS Hulk | 231,073 | 0.993754 | 0.984712 |
| DoS Slowhttptest | 5,499 | 0.998336 | 0.828637 |
| DoS slowloris | 5,796 | 0.999345 | 0.889057 |
| FTP-Patator | 7,938 | 0.991102 | 0.584745 |
| Heartbleed | 11 | 0.991125 | 0.003648 |
| Infiltration | 36 | 0.926563 | 0.000927 |
| PortScan | 158,930 | 0.888636 | 0.610174 |
| SSH-Patator | 5,897 | 0.969184 | 0.191070 |
| Web Attack – Brute Force | 1,507 | 0.999021 | 0.774377 |
| Web Attack – SQL Injection | 21 | 0.998667 | 0.028885 |
| Web Attack – XSS | 652 | 0.999390 | 0.715800 |

Each test pairs the withheld attack with separately held-out benign records. Exact-feature overlap with training is excluded, but this does not eliminate more subtle similarities. The test prevalence and sample sizes differ, so average precision must be interpreted with those base rates. In particular, very small attack samples do not support strong generalization claims.

## Multiclass

- **Classes evaluated:** 12 (three categories with 100 or fewer examples were excluded).
- **Test records:** 570,738.
- **Accuracy:** 93.35%.
- **Macro-F1:** 0.426024.
- **Weighted-F1:** 0.943001.

The confusion matrix and the per-class report are under `results/`. Despite high overall accuracy, class-level performance is uneven.

## What remains uncertain

Only one dataset and one seed were evaluated. Exact-feature grouping addresses exact duplicate rows, but not all dataset dependencies. The cross-day test combines multiple kinds of change, and these results do not establish deployment performance or the effect of time independently. Input dataset names and byte sizes were recorded, but the run does not contain independently verified file hashes.

The raw saved scores in `results/scores/` make it possible to independently recompute the reported metrics with `python scripts/verify_saved_results.py` without retraining the model.

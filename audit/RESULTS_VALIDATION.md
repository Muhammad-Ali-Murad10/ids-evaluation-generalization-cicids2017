# Results verification

The numerical evidence for this study is stored in `results/`.

- **17 binary evaluations:** recorded ROC-AUC and average precision can be recalculated from the associated `results/scores/*.npz` arrays.
- **Multiclass:** the recorded 12-class accuracy and macro-F1 can be recalculated from the stored predictions; the confusion matrix has 570,738 records.
- **CSV/JSON:** each summary describes the same recorded dataset and model configuration.

Run the checks from the repository root:

```bash
python scripts/verify_saved_results.py
```

These checks assess arithmetic consistency of the stored predictions and metrics. They are not a new full training run, nor an independent check of raw dataset integrity. The study contains one recorded seed; broader generalization and statistical uncertainty remain open questions.

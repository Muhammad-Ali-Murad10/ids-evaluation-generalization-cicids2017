# Manuscript and figures

The research manuscript is being finalized separately. This folder contains the plots linked to the current recorded experiment; the manuscript PDF will be added after its final review.

- `figures/Fig3_Binary_AUC.*`: binary ROC-AUC across three evaluation conditions.
- `figures/Fig4_Unseen_Attack_AUC.*`: ROC-AUC for all 14 withheld attack categories.
- `figures/Fig5_Confusion_Matrix.*`: the 12-class confusion matrix (570,738 test records).

To regenerate the charts from `results/`:

```bash
python scripts/generate_figures.py
```

The charts correspond to a recorded single-seed experiment; they do not establish additional validation runs.

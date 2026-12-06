# Intrusion Detection Evaluation on CIC-IDS2017

I wanted to understand something about machine-learning intrusion detection: **why can a model perform so well on a test dataset, and what happens when we test it on different traffic or attack types?**

I explored this question using CIC-IDS2017 and LightGBM. Instead of trying to build a more complicated model, I compared how the same approach behaved under different evaluation conditions.

## What I tested

- **Random group-disjoint split:** binary classification of benign and malicious traffic.
- **Cross-day testing:** train on Monday–Wednesday traffic and evaluate on Thursday–Friday traffic.
- **Feature ablation:** remove `Destination Port` and `Init_Win_bytes_forward` while keeping the same train/test split.
- **Leave-one-attack-out:** exclude an attack category from training and test how the model ranks that unseen category against separate benign traffic.
- **Multiclass classification:** evaluate how well the model recognizes 12 retained traffic classes, including minority attacks.

I used 78 numeric traffic features in the main experiments, training-only median imputation, and exact-feature grouping to keep identical feature rows out of both sides of the relevant splits. These safeguards do not remove every source of dependence between network flows.

## Results

The following results are from **one recorded Kaggle run (seed 42)**.

| Evaluation | Result |
|---|---:|
| Random group-disjoint ROC-AUC | 0.999930 |
| Cross-day ROC-AUC | 0.516964 |
| Two-feature ablation ROC-AUC | 0.999538 |
| Bot held-out ROC-AUC | 0.731528 |
| FTP-Patator held-out ROC-AUC | 0.991102 |
| Multiclass accuracy | 93.35% |
| Multiclass macro-F1 | 0.426024 |

What stood out to me was how much the evaluation conditions changed the results. The cross-day test is **not a test of time drift alone**: the days also contain different attack families. In multiclass testing, overall accuracy was high while performance varied between classes.

The full results, including all 14 withheld attack categories, class counts, and average-precision scores, are in [RESULTS.md](RESULTS.md). The original prediction scores are available in [results/](results/) so the recorded metrics can be checked.

## Run the experiment

The data comes from the [CIC-IDS2017 project](https://www.unb.ca/cic/datasets/ids-2017.html). I ran the experiment using the eight CSV files available in this [Kaggle dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset). The CSV files themselves are **not uploaded here**.

1. Create a Kaggle notebook and attach the eight-file dataset.
2. Open [`notebooks/IDS_Evaluation_CICIDS2017.ipynb`](notebooks/IDS_Evaluation_CICIDS2017.ipynb).
3. Use **CPU** (no accelerator required); sufficient RAM is important for the 2.83-million-row dataset.
4. Run all cells. The notebook exports CSV/JSON results and prediction scores to `/kaggle/working/ids_evaluation_results/`.

The same evaluation code is also available in [`src/evaluate_ids.py`](src/evaluate_ids.py). The recorded run used LightGBM on CPU with 50 boosting rounds. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) explains the setup and limitations.

To verify the stored results without running model training again:

```bash
python -m pip install -r requirements.txt
python scripts/verify_saved_results.py
```

To recreate Figures 3–5 from the saved result tables:

```bash
python scripts/generate_figures.py
```

## Files

| Location | Contents |
|---|---|
| [`notebooks/`](notebooks/) | Kaggle notebook for all five evaluations |
| [`src/`](src/) | Python version of the experiment |
| [`results/`](results/) | Saved metrics, class counts, model configuration and prediction evidence |
| [`paper/figures/`](paper/figures/) | Figures generated from current results |
| [`scripts/`](scripts/) | Metric verification and plotting scripts |
| [`RESULTS.md`](RESULTS.md) | Full results and observations |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | Data handling, setup, and limitations |
| [`PROJECT_STORY.md`](PROJECT_STORY.md) | Why I investigated this question and what I learned |

## What this experiment does not establish

This is a study of **evaluation behavior**, not a proposed new IDS algorithm. It uses one dataset, one LightGBM configuration, and one recorded seed. The test distributions differ, and the experiments do not establish the independent causal effect of temporal drift or performance in a real deployment. More controlled comparisons and additional datasets would be useful next steps.

I have also prepared a research manuscript based on the study. It is being handled separately and is not presented here as a peer-reviewed publication.

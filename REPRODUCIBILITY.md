# Reproducing the IDS evaluation

## Dataset and environment

- **Dataset:** CIC-IDS2017 eight working-hours CSVs (2,830,743 network-flow rows).
- **Source used:** [Kaggle network intrusion dataset](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset).
- **Main features:** 78 numeric network-flow features.
- **Model:** LightGBM trained on CPU, 50 boosting rounds.
- **Recorded random seed:** 42.
- **Recorded runtime versions:** see `results/run_metadata.json` (including Python, NumPy, pandas, LightGBM, and scikit-learn).

The source data is not redistributed here. Input file names, sizes, and row counts are recorded, but this run does not have independently established dataset SHA-256 checksums.

## Run in Kaggle

1. Attach the eight-file dataset in Kaggle Inputs.
2. Open `notebooks/IDS_Evaluation_CICIDS2017.ipynb`.
3. Use CPU (accelerator: None), with sufficient RAM for the dataset.
4. Run from the first cell and save the outputs. Results are written to `/kaggle/working/ids_evaluation_results/`.

The same code is included as `src/evaluate_ids.py` and can be run with `IDS_INPUT_ROOT` set to the dataset directory. Different library versions or different data files can affect results.

## Evaluation safeguards

- Training-only median imputation within each experiment.
- Group-disjoint random splits based on exact-feature fingerprints.
- Test records with identical training fingerprints excluded from cross-day testing.
- Held-out attack categories excluded from training; separate benign test records used.
- Saved prediction scores for every binary experiment and multiclass evaluation.

These steps do not establish independence of near-duplicate flows or traffic from shared hosts/sessions.

## Check recorded results without retraining

```bash
python -m pip install -r requirements.txt
python scripts/verify_saved_results.py
python scripts/generate_figures.py
```

The verifier checks metric calculations against the saved predictions. It does not independently rerun the full experiment or verify the original CSV bytes. Only one training seed has been recorded.

## Notes on the stored configuration

`results/run_metadata.json` preserves the dataset filenames, observed file sizes, feature list, model settings, environment and run configuration. The two descriptive fields `experiment` and `status` have been standardized for repository presentation; numeric results and experimental settings were not changed. The recorded prediction arrays and metric files are retained without alteration.

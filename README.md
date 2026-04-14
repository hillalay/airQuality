# Beijing PM2.5 Prediction ML

This repository contains data preparation, exploratory analysis, and multi-horizon PM2.5 forecasting experiments for the Beijing air quality dataset.

## Project Structure

- `data/raw/`: original station-level datasets
- `data/processed/`: cleaned and encoded datasets used for modeling
- `notebooks/`: exploratory and experiment notebooks
- `src/`: reusable Python scripts and modules
- `results/`: generated figures and tabular outputs
- `report/`: final report files

## Getting Started

1. Install dependencies from `requirements.txt`.
2. Use the notebooks in `notebooks/` for data understanding, preprocessing, EDA, and experiment analysis.
3. Run `src/modeling_experiments.py` for the current end-to-end experiment pipeline.

```bash
pip install -r requirements.txt
```

## Running Experiments

### Pilot Dataset

```bash
python src/modeling_experiments.py
```

The default configuration uses the pilot dataset and writes outputs to `results/pilot/`.

### Full Dataset

```bash
python src/modeling_experiments.py --data data/processed/air_quality_all_clean_encoded.csv --output-dir results/full
```

### Optional Parameters

```bash
python src/modeling_experiments.py --top-k 12 --test-size 0.2 --svr-max-train-samples 8000
```

- `--top-k`: number of selected features
- `--test-size`: chronological test split ratio
- `--svr-max-train-samples`: training cap for SVR to keep runtime manageable

## Outputs

The script writes the following files to the specified output directory:

- `baseline_metrics.csv`
- `selected_metrics.csv`
- `feature_selection_comparison.csv`
- `selected_features.csv`
- `feature_importance.csv`
- `report_draft.md`

## Current Modeling Entry Point

The active experiment script is:

- `src/modeling_experiments.py`

## Supporting Modules

The pipeline uses the following supporting modules:

- `src/preprocess.py`
- `src/create_targets.py`
- `src/train_models.py`
- `src/evaluate_models.py`
- `src/feature_selection.py`

# Kobie Loyalty ML Pipeline

This repository contains a reproducible pipeline for Track C: Dynamic Member Segmentation and Activation. It turns raw Kobie loyalty files into behavioral segments, state assignments, next-segment transition predictions, segment profiles, and business activation artifacts.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline from raw training files:

```bash
python pipeline.py \
  --data_dir ./data/train \
  --observation_date 2025-12-31 \
  --output_dir ./outputs
```

`./data/train` should contain:

```text
members.parquet
transactions.parquet
engagement_events.parquet
```

The pipeline also accepts a prebuilt feature-matrix parquet file as `--data_dir` for local validation.

## Required Outputs

The command above writes:

```text
segment_assignments.csv
state_assignments.csv
transition_predictions.csv
segment_profiles.json
feature_descriptions.json
```

It also writes scored interpretability artifacts under `outputs/evaluation/`, including segment-state matrices, state-transition matrices, stability summaries, confidence deciles, member journeys, and decision recommendations.

## Modeling Summary

The solution uses a two-layer loyalty intelligence design:

- Behavioral segments: stable unsupervised member archetypes built with scaled behavioral features, PCA, and KMeans.
- Loyalty-native states: current behavioral posture explained with adaptive, snapshot-relative evidence.
- Transition prediction: supervised next-segment prediction when a segment-transition artifact is available, with Markov transition fallback.

The final output contract is next-segment prediction. The older `transition_xgb.joblib` artifact predicts next loyalty state and is not used for `transition_predictions.csv`. If a supervised segment-transition artifact is unavailable, the pipeline still produces valid transition outputs using a reproducible Markov segment-transition matrix.

## Reproducibility

Random seeds are fixed in model training and validation scripts. Pipeline inference is deterministic for the same inputs, model artifacts, and observation date.

The pipeline is parameterized by `--observation_date`. Raw mode builds features using events and transactions on or before the requested date only, avoiding future leakage.

## Final Sanity Checks

After a clean run:

```bash
wc -l outputs/segment_assignments.csv
wc -l outputs/state_assignments.csv
wc -l outputs/transition_predictions.csv
head -2 outputs/transition_predictions.csv
cat outputs/evaluation/transition_model_metadata.json
```

The three CSV row counts should match, excluding headers. `transition_predictions.csv` should include probability columns for all segment IDs, such as `prob_S00`, `prob_S01`, and so on.

## Important Notes

- No external data is used.
- Raw data mode filters temporally and does not use records after `observation_date`.
- SHAP is not required for pipeline execution. Interpretability is provided through permutation importance where available, confidence deciles, segment-state matrices, member journeys, and activation recommendations.

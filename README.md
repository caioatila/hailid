# hailid

Leakage-safe pipeline for the satellite-based identification of hail-producing storms over Brazil from GOES-16 ABI and GLM observations, with gradient-boosted trees (XGBoost), simple baselines, event-level evaluation and model attributions (TreeSHAP, accumulated local effects).

This is the code behind every number, table and figure of:

> Sena, C. Á. P., Negri, R. G., & Gava, M. L. L. M. *Satellite-observed cloud-top and lightning signatures of hail-producing storms over Brazil.* Submitted to *Dynamics of Atmospheres and Oceans* (revised version, 2026).

The data are **not** included (see [Data](#data)). The tests run on synthetic data and need nothing else.

## Installation

```bash
conda env create -f environment.yml && conda activate hailid   # or any Python >= 3.11 environment
pip install -e ".[test]"
pytest -p no:warnings                                          # synthetic data only
```

The results in the paper were produced with Python 3.12 on CPU (`tree_method: hist`, deterministic for a given seed). Record the exact environment of your own runs with `conda env export > environment.lock.yml`.

## Data

Each row of the input files is one *storm observation*: a storm polygon tracked with TATHU (10.3 µm brightness temperature ≤ 233.15 K, area ≥ 400 km²) at one GOES-16 full-disk scan, with 17 features and a label. A storm family (`name`) is the unit of independence. The expected files and columns are described in [`data/README.md`](data/README.md).

- The storm features and labels used in the paper are available from the corresponding author on reasonable request, without the attributes of the PREVots hail reports. PREVots reports are not public and are not part of this repository.
- GOES-16 ABI and GLM data are freely available through the NOAA Open Data Dissemination program.
- The earlier dataset of tracked hail-producing storms (HIToB; different tracking configuration, no storms without reports, no lightning) is available at <https://doi.org/10.5281/zenodo.11152457>.

## Protocol

For each hyperparameter set and each seed:

1. Fit on 2021–2022 with early stopping monitored **only** on 2023.
2. Select the decision threshold on 2023 by maximising the critical success index (grid 0.00–1.00, step 0.01; lowest threshold on ties).
3. Refit on 2021–2023 with `n_estimators = best_iteration + 1` and **no** evaluation set.
4. Predict once on 2024.

No storm family is shared between a training-side partition and the partition used to evaluate it. Tests in `tests/test_protocol.py` fail if any 2024 row reaches training, early stopping, threshold selection, the regularisation choice of the logistic regression or a rule threshold. Validation scores (`VALIDATION_OPTIMISTIC_*`) are not performance estimates, and the 2024 threshold curve is saved as `*_DIAGNOSTIC_ONLY.csv` and must not be used to choose anything.

The hyperparameter sets `H_nan` and `H_resc` in `configs/revision.yaml` are the best trials of two Optuna studies (4,000 trials each) that fitted on 2021–2022 and used 2023 as early-stopping set and objective (AUC). No 2024 data entered them. `n_estimators` is used only as the cap on boosting rounds.

## Usage

```bash
# 1. Optional: source of each negative observation ("hard" or "soft"), from the tracking GeoPackages (opened read-only)
python scripts/export_negative_sources.py --hard hard_negatives.gpkg --soft soft_negatives.gpkg --out data/negative_sources.csv

# 2. Put the data files in data/ (or edit the paths in configs/revision.yaml), then
hailid describe  --config configs/revision.yaml                          # descriptive tables
hailid run       --config configs/revision.yaml --only resc__H_resc --seeds 0   # quick check
hailid run       --config configs/revision.yaml                          # 9 runs x 10 seeds
hailid baselines --config configs/revision.yaml                          # rules and logistic regression
hailid evaluate  --config configs/revision.yaml                          # confidence intervals, families, latitude bands, subsets
hailid compare   --config configs/revision.yaml                          # paired differences
hailid explain   --config configs/revision.yaml                          # TreeSHAP and ALE on the saved models

# 3. Report-timing analysis (v1.1.0): training positives restricted to <= 10 min from their report
hailid run       --config configs/report_timing.yaml --hide-test         # prints 2023 CSI instead of 2024 scores
hailid evaluate  --config configs/report_timing.yaml
hailid compare   --config configs/report_timing.yaml
```

`hailid` is installed as a command; `python -m hailid.cli` is equivalent. Inputs are only read; everything is written under `results/` (ignored by git).

Each saved run records a *training hash* (features, protocol, XGBoost settings, the run's hyperparameters, GLM settings and the SHA-256 of its input files), the configuration hash, the git commit and the package versions. `evaluate` and `compare` refuse a run whose training hash no longer matches. File paths are excluded from the configuration hash, so the same experiment has the same hash on any machine; `configs/revision.yaml` has hash `b048be974a18`, the one recorded with the attribution results (`explain`) of the paper; the model runs of the paper were recorded under `5e7ae17fd61d`, before the `explain` section was added to the configuration, with the same training hashes. `configs/report_timing.yaml` has hash `3de560e7a2d2`.

## Runs (`experiments.grid`)

| Run | Purpose |
|---|---|
| `nan__H_nan`, `nan__H_resc`, `resc__H_nan`, `resc__H_resc` | dataset with missing ABI values vs. rescued dataset × hyperparameter set (2 × 2); `resc__H_resc` is the main model |
| `resc__H_resc__hard_only`, `__no_lat`, `__hard_only__no_lat` | negative-sample design (filter applied to training partitions only) and the latitude feature |
| `resc__H_resc__glm_density`, `__sum_to_density` | area-normalised lightning (flashes km⁻² min⁻¹) |
| `baseline__*` | single-feature threshold rules, a two-feature rule and logistic regression |
| `resc__H_resc__pos10`, `__pos10__spw`, `__pos10__negsub` (`configs/report_timing.yaml`, v1.1.0) | hail-producing training observations restricted to ≤ 10 min from their nearest report, without and with a correction of the class balance (`scale_pos_weight` rescaled, or negative storm families removed at random to the original ratio); validation and test rows unchanged |

Every run is selected on the same 2023 data and evaluated on the same 2024 rows. The labels `EXP-xx` in the configuration refer to the experiments of the revision.

## Outputs

- `grid_per_seed.csv`, `grid_summary_across_seeds.csv`: per seed (and mean ± SD across seeds) the threshold, best iteration, 2024 scores (POD, FAR, CSI, HSS, frequency bias, F1, AUC-ROC, average precision, Brier, Brier skill score) and sensitivity runs.
- `runs/<id>/seed<NN>/`: final model (`model.json`), predictions, threshold curves, importance, `run.json` (provenance) and `evaluation.json`.
- `evaluation_long.csv`: scope (all, latitude band, hard negatives only, exploratory subsets) × level (observation, with storm-family or convective-day clusters; storm family; storm family with length-matched negatives; hail report) × metric, with 95% bootstrap intervals.
- `comparisons_paired.csv`: paired storm-family bootstrap differences between runs.
- `describe/`: descriptive tables.
- `explain/`: SHAP expected value, mean |SHAP| and gain across seeds, SHAP interaction values for all feature pairs, first- and second-order ALE with the location of the largest decreases, and the split thresholds used by the trees, all in log-odds.
- `config_resolved.json`: the exact configuration used.
- Report-timing analysis (v1.1.0): a `report_offset_min` column in the predictions (minutes to the nearest matched report, computed from `horario_relato`); scopes `positives_within_10min` in `evaluation_long.csv` and `comparisons_paired.csv`; POD of test positives by offset bin (`positives offset 0-10 min`, …, storm-family bootstrap). In that scope, use paired differences only: the test set is not the same as in the main evaluation.

## Known limitations

- Scores of class-weighted models are not probabilities: Brier scores of raw scores are labelled `*_uncalibrated_score`; reliability is assessed after isotonic recalibration on 2023.
- Storm-family intervals treat families as independent; convective-day intervals are the sensitivity check.
- The length-matched family evaluation uses one random draw of negative windows.
- For rule baselines, missing feature values are ranked just below the 2023 minimum; this affects their AUC and average precision only.
- The paired comparisons are not adjusted for multiplicity.
- The subsets by brightness temperature and area are post hoc and labelled exploratory.
- The GLM outage rule (scans with ≥ 20 polygons and no flash anywhere) is a heuristic; candidate scans are listed by `describe`.
- Attributions use tree-path-dependent TreeSHAP; interventional SHAP is not computed. ALE uses quantile bins (40 for 1-D, 10 × 10 for 2-D).

## Changes

- **1.1.0** (2026-12-17): run options `max_report_offset_min`, `rescale_pos_weight`, `negative_subsample`; evaluation scopes by time between storm and report; `run --hide-test`; code version and source hash in the provenance record; `configs/report_timing.yaml`. Runs without the new options are unchanged (identical models to 1.0.0).
- **1.0.0** (2026-12-16): first public release.

## Citation and licence

Please cite the paper above and this repository (see `CITATION.cff`). Released under the MIT licence (`LICENSE`).

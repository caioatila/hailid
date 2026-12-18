# Input data (not distributed)

Place the input files here, or edit the paths in `configs/revision.yaml` and `configs/report_timing.yaml`. Nothing in this folder except this file is tracked by git.

| File | Content |
|---|---|
| `model_training_set_com_nan.csv` | storm observations of 2021–2023, ABI statistics with missing values where a band was missing |
| `model_training_set_preenchido.csv` | the same observations with the missing ABI statistics re-extracted from the raw NOAA files ("rescued") |
| `model_val_set_com_nan.csv`, `model_val_set_preenchido.csv` | the same for 2024 (the two versions are identical in 2024) |
| `negative_sources.csv` | optional: `name, timestamp, neg_source` (`hard` or `soft`) for every negative observation, from `scripts/export_negative_sources.py` |

The two dataset versions must contain the same rows; `hailid run` checks this before training.

## Columns of the observation files

| Column | Meaning | Unit |
|---|---|---|
| `name` | TATHU storm-family identifier (read as text) | — |
| `timestamp` | ABI full-disk scan time, ISO 8601, UTC | — |
| `label` | 1 if the polygon matched a hail report within the report's time and location uncertainty, else 0 | — |
| `count` | number of 2-km pixels of the latitude–longitude grid in the polygon (nominal area 4 km² per pixel) | pixels |
| `irw_min`, `irw_mean`, `irw_std` | 10.3 µm brightness temperature statistics in the polygon | K |
| `cphase_min`, `cphase_mean`, `cphase_max`, `cphase_std` | 8.4 µm brightness temperature statistics | K |
| `llwv_min`, `llwv_mean`, `llwv_max`, `llwv_std` | 7.3 µm brightness temperature statistics | K |
| `nae` | normalized area expansion between consecutive scans, (A_t − A_{t−1})/(Ā Δt); 0 at first detection | s⁻¹ |
| `glm_mean`, `glm_max` | mean (over the 8-km cells with at least one flash) and maximum GLM flash count per 8-km cell whose centre lies in the polygon, over the 10 min starting at the scan time | flashes cell⁻¹ (10 min)⁻¹ |
| `glm_sum` | total GLM flashes in the polygon over the same 10 min | flashes (10 min)⁻¹ |
| `lat_ct` | latitude of the polygon centroid | degrees |
| `id_relato` | optional: identifier of the matched report; needed only for the report-level detection rate | — |
| `horario_relato` | optional: time of the matched report (ISO 8601, UTC); needed only for the report-timing analysis (v1.1.0) | — |
| `event` | optional: TATHU event type (spontaneous generation, continuity, split, merge) | — |

GLM statistics may be empty when no flash was observed in the polygon; with `glm_nan_means_zero: true` they are set to 0. In the original files a polygon matched to several reports appears once per report; with `deduplicate_observations: true` each observation is kept once. Statistics with ABI fill values (65535) are set to missing with `abi_invalid_to_nan: true`. Other columns (for example `geometry`) are ignored.

The files used in the paper are available from the corresponding author on reasonable request, without the attributes of the PREVots reports (so without `id_relato` and `horario_relato`).

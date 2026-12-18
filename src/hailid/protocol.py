"""Leakage-safe training and evaluation protocol.

Protocol (one seed, one hyperparameter set):

1. Fit on ``fit_years`` (2021-2022) with early stopping monitored **only** on
   ``val_years`` (2023). Record ``best_iteration``.
2. Select the decision threshold on the 2023 predictions by maximising CSI.
3. Refit on ``final_train_years`` (2021-2023) with ``n_estimators =
   best_iteration + 1`` and no evaluation set.
4. Predict once on ``test_years`` (2024).

Storm families shared between partitions are removed from the earlier
partition (fit vs. validation and test; validation vs. test; final training vs.
test), so no family feeds model building and also the data used to evaluate it.

The hyperparameters themselves come from Optuna studies that fitted on
2021-2022 and validated on 2023 only (see README, "Hyperparameter provenance").
Because 2023 drives hyperparameters, early stopping and the threshold,
validation-year scores are optimistic and are not reported as performance.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

from .data import select_by_years
from .metrics import threshold_curve


@dataclass
class ProtocolResult:
    """Outputs of one protocol run.

    ``test_predictions`` holds the final (refitted) model scores in ``score``,
    the stage-1 model scores in ``score_norefit`` (sensitivity: no refit) and
    their isotonic recalibration fitted on 2023 in ``prob_norefit_calibrated``.
    """

    threshold: float
    best_iteration: int
    hit_round_cap: bool
    base_rate_train: float
    val_predictions: pd.DataFrame
    test_predictions: pd.DataFrame
    val_curve: dict[str, np.ndarray]
    test_curve_diagnostic: dict[str, np.ndarray]
    n_rows: dict[str, int]
    dropped_shared_families: dict[str, int]
    model: Any = field(repr=False, default=None)


def drop_shared_families(train: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove from ``train`` every family that also occurs in ``evaluation``.

    Returns
    -------
    (DataFrame, int)
        Filtered training rows and the number of shared families removed.
    """
    shared = set(train["name"]).intersection(evaluation["name"])
    return train[~train["name"].isin(shared)], len(shared)


def partitions(df: pd.DataFrame, protocol: dict[str, Any], train_mask: pd.Series | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Build fit / validation / final-training / test partitions without shared families.

    Parameters
    ----------
    df : DataFrame
        All observations.
    protocol : dict
        Year definitions.
    train_mask : Series of bool, optional
        Rows allowed in the *training* partitions (fit and final training), e.g.
        to restrict negatives to one source. Validation and test are never filtered,
        so every variant is selected and evaluated on the same data.
    """
    allowed = df if train_mask is None else df[train_mask.reindex(df.index, fill_value=False)]
    fit = select_by_years(allowed, protocol["fit_years"])
    final = select_by_years(allowed, protocol["final_train_years"])
    val = select_by_years(df, protocol["val_years"])
    test = select_by_years(df, protocol["test_years"])
    val, n_val_test = drop_shared_families(val, test)
    fit, n_fit_val = drop_shared_families(fit, val)
    fit, n_fit_test = drop_shared_families(fit, test)
    final, n_final_test = drop_shared_families(final, test)
    for a, b in ((fit, val), (fit, test), (val, test), (final, test)):
        if set(a["name"]) & set(b["name"]):
            raise RuntimeError("a storm family is shared between partitions")
    if set(final["year"]) & set(test["year"]):
        raise RuntimeError("test years leaked into training")
    return ({"fit": fit, "val": val, "final": final, "test": test},
            {"val_vs_test": n_val_test, "fit_vs_val": n_fit_val, "fit_vs_test": n_fit_test, "final_vs_test": n_final_test})


def select_threshold(y_val: np.ndarray, p_val: np.ndarray, grid: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    """Threshold maximising CSI on validation data (lowest threshold on ties)."""
    curve = threshold_curve(y_val, p_val, grid)
    csi = np.nan_to_num(curve["csi"], nan=-1.0)
    return float(grid[int(np.argmax(csi))]), curve


def threshold_for_recall(y_val: np.ndarray, p_val: np.ndarray, grid: np.ndarray, target_recall: float) -> float:
    """Largest grid threshold whose validation recall is at least ``target_recall``."""
    curve = threshold_curve(y_val, p_val, grid)
    ok = np.where(np.nan_to_num(curve["pod"], nan=0.0) >= target_recall)[0]
    return float(grid[ok.max()]) if ok.size else float(grid[0])


def make_threshold_grid(spec: dict[str, float]) -> np.ndarray:
    """Inclusive grid from ``{'start', 'stop', 'step'}``."""
    n = int(round((spec["stop"] - spec["start"]) / spec["step"])) + 1
    return np.round(np.linspace(spec["start"], spec["stop"], n), 10)


def _xgb(params: dict[str, Any], common: dict[str, Any], seed: int, **extra: Any) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**{**common, **params, **extra, "random_state": seed})


def run_protocol(df: pd.DataFrame, features: list[str], params: dict[str, Any], xgb_common: dict[str, Any],
                 protocol: dict[str, Any], seed: int, train_mask: pd.Series | None = None) -> ProtocolResult:
    """Run the corrected protocol for one hyperparameter set and seed.

    Parameters
    ----------
    df : DataFrame
        All observations (2021-2024) with ``year``, ``name``, ``label`` and features.
    features : list of str
        Model inputs.
    params : dict
        XGBoost hyperparameters; ``n_estimators`` is the maximum number of rounds.
    xgb_common : dict
        Settings shared by all models (tree method, device, n_jobs, eval metric).
    protocol : dict
        Years, early-stopping rounds and threshold grid.
    seed : int
        Random seed for row/column subsampling.
    train_mask : Series of bool, optional
        Restricts the training partitions only (see :func:`partitions`).

    Returns
    -------
    ProtocolResult
    """
    parts, dropped = partitions(df, protocol, train_mask)
    fit, val, final, test = parts["fit"], parts["val"], parts["final"], parts["test"]
    grid = make_threshold_grid(protocol["threshold_grid"])

    # Stage 1: early stopping on validation only.
    m1 = _xgb(params, xgb_common, seed, early_stopping_rounds=protocol["early_stopping_rounds"])
    m1.fit(fit[features], fit["label"], eval_set=[(val[features], val["label"])], verbose=False)
    best_it = int(m1.best_iteration)
    hit_cap = best_it >= params["n_estimators"] - 1
    if hit_cap:
        warnings.warn(f"best iteration {best_it} reached the round cap; consider a larger n_estimators", stacklevel=2)
    rng1 = (0, best_it + 1)
    p_val = m1.predict_proba(val[features], iteration_range=rng1)[:, 1]

    # Stage 2: threshold on validation only; isotonic recalibration on validation only.
    thr, curve = select_threshold(val["label"].to_numpy(), p_val, grid)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, val["label"].to_numpy())

    # Stage 3: refit with the number of trees fixed by stage 1; no evaluation set.
    m2 = _xgb({**params, "n_estimators": best_it + 1}, xgb_common, seed)
    m2.fit(final[features], final["label"], verbose=False)

    # Stage 4: single prediction on the test years (+ no-refit sensitivity from stage 1).
    p_test = m2.predict_proba(test[features])[:, 1]
    p_test_norefit = m1.predict_proba(test[features], iteration_range=rng1)[:, 1]

    keep = [c for c in ("name", "timestamp", "year", "label", "lat_ct", "id_relato", "id_relatos", "neg_source",
                        "area_km2", "irw_min", "cphase_min", "report_offset_min") if c in df.columns]
    test_pred = test[keep].assign(score=p_test, score_norefit=p_test_norefit,
                                  prob_norefit_calibrated=iso.predict(p_test_norefit))
    return ProtocolResult(
        threshold=thr, best_iteration=best_it, hit_round_cap=hit_cap,
        base_rate_train=float(partitions(df, protocol)[0]["final"]["label"].mean()),   # unmasked: comparable across runs
        val_predictions=val[keep].assign(score=p_val).reset_index(drop=True),
        test_predictions=test_pred.reset_index(drop=True),
        val_curve=curve,
        test_curve_diagnostic=threshold_curve(test["label"].to_numpy(), p_test, grid),
        n_rows={k: len(v) for k, v in parts.items()},
        dropped_shared_families=dropped,
        model=m2,
    )

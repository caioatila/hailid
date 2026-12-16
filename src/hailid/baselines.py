"""Simple reference methods evaluated under the same temporal protocol.

Every rule threshold and every logistic-regression choice is made on the
validation year (2023); the test year (2024) is used once. Each method returns
a test-set *score* and a *threshold* in score units, so it is evaluated by the
same code as the XGBoost model (observation, family and band level).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .metrics import scores_from_counts
from .protocol import make_threshold_grid, partitions, select_threshold

HEAVY_TAILED = ("count", "area_km2", "glm_mean", "glm_max", "glm_sum", "glm_density")


def _csi(y: np.ndarray, pred: np.ndarray) -> float:
    a = np.sum(pred & y)
    b = np.sum(pred & ~y)
    c = np.sum(~pred & y)
    return float(scores_from_counts(a, b, c, 0)["csi"])


def _rule_score(values: np.ndarray, sign: int, floor: float) -> np.ndarray:
    """Finite monotone score (larger = more hail-like); NaN is mapped to ``floor``."""
    s = sign * values.astype(float)
    return np.where(np.isfinite(s), s, floor)


def single_rule(val: pd.DataFrame, test: pd.DataFrame, feature: str, sign: int, n_q: int = 200) -> dict[str, Any]:
    """One-feature rule ``feature >= t`` (sign=+1) or ``feature <= t`` (sign=-1).

    Parameters
    ----------
    val, test : DataFrame
        Validation (threshold choice) and test (evaluation) observations.
    feature : str
        Feature name.
    sign : {1, -1}
        Direction of the rule.
    n_q : int
        Number of validation quantiles tried as thresholds.

    Returns
    -------
    dict
        ``name``, physical ``rule`` string, test ``score`` (= sign * feature) and
        ``threshold`` in score units; ``binary`` is False.
    """
    raw_v = sign * val[feature].to_numpy(float)
    floor = float(np.nanmin(raw_v)) - 1.0
    sv = _rule_score(val[feature].to_numpy(), sign, floor)
    st = _rule_score(test[feature].to_numpy(), sign, floor)
    cand = np.unique(np.quantile(sv, np.linspace(0, 1, n_q)))
    yv = val["label"].to_numpy().astype(bool)
    best = float(max(cand, key=lambda t: _csi(yv, sv >= t)))
    phys = f"{feature} >= {best:.4g}" if sign > 0 else f"{feature} <= {-best:.4g}"
    return {"name": f"rule_{feature}", "rule": phys, "score": st, "threshold": best, "binary": False, "probabilistic": False}


def and_rule(val: pd.DataFrame, test: pd.DataFrame, f1: str, s1: int, f2: str, s2: int, n_q: int = 30) -> dict[str, Any]:
    """Two-feature AND rule; both thresholds maximise validation CSI. Output is yes/no (``binary``)."""
    fl1 = float(np.nanmin(s1 * val[f1].to_numpy(float))) - 1.0
    fl2 = float(np.nanmin(s2 * val[f2].to_numpy(float))) - 1.0
    a_v, b_v = _rule_score(val[f1].to_numpy(), s1, fl1), _rule_score(val[f2].to_numpy(), s2, fl2)
    a_t, b_t = _rule_score(test[f1].to_numpy(), s1, fl1), _rule_score(test[f2].to_numpy(), s2, fl2)
    qa = np.unique(np.quantile(a_v, np.linspace(0, 1, n_q)))
    qb = np.unique(np.quantile(b_v, np.linspace(0, 1, n_q)))
    yv = val["label"].to_numpy().astype(bool)
    ta, tb = max(((x, z) for x in qa for z in qb), key=lambda t: _csi(yv, (a_v >= t[0]) & (b_v >= t[1])))

    def phys(f: str, s: int, t: float) -> str:
        return f"{f} >= {t:.4g}" if s > 0 else f"{f} <= {-t:.4g}"

    return {"name": f"rule_{f1}_and_{f2}", "rule": f"{phys(f1, s1, ta)} AND {phys(f2, s2, tb)}",
            "score": ((a_t >= ta) & (b_t >= tb)).astype(float), "threshold": 0.5, "binary": True, "probabilistic": False}


def _logistic_model(features: list[str], c: float, seed: int) -> Pipeline:
    heavy = [f for f in features if f in HEAVY_TAILED]
    other = [f for f in features if f not in HEAVY_TAILED]
    pre = ColumnTransformer([
        ("heavy", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(np.log1p)), heavy),
        ("other", SimpleImputer(strategy="median", add_indicator=True), other),
    ])
    return make_pipeline(pre, StandardScaler(),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed))


def logistic(df: pd.DataFrame, features: list[str], protocol: dict[str, Any], c_grid: list[float], seed: int) -> dict[str, Any]:
    """Logistic regression under the same protocol as the XGBoost model.

    Heavy-tailed counts are log1p-transformed (decided a priori), missing values
    are median-imputed with indicators, and inputs are standardised; all of this
    is fitted on training partitions only. C is chosen by validation AUC, the
    threshold by validation CSI; the model is refit on the final training years
    and scored once on the test years.
    """
    parts, _ = partitions(df, protocol)
    fit, val, final, test = parts["fit"], parts["val"], parts["final"], parts["test"]

    def val_auc(c: float) -> float:
        m = _logistic_model(features, c, seed).fit(fit[features], fit["label"])
        return float(roc_auc_score(val["label"], m.predict_proba(val[features])[:, 1]))

    best_c = max(c_grid, key=val_auc)
    p_val = _logistic_model(features, best_c, seed).fit(fit[features], fit["label"]).predict_proba(val[features])[:, 1]
    thr, _ = select_threshold(val["label"].to_numpy(), p_val, make_threshold_grid(protocol["threshold_grid"]))
    p_test = _logistic_model(features, best_c, seed).fit(final[features], final["label"]).predict_proba(test[features])[:, 1]
    return {"name": "logistic_regression", "rule": f"C={best_c}", "score": p_test, "threshold": thr, "binary": False,
            "probabilistic": True}

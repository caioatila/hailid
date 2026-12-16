"""Cluster (block) bootstrap.

Successive observations of a tracked storm are not independent, so confidence
intervals resample whole clusters (storm families by default; UTC days as a
sensitivity). Each replicate draws G clusters with replacement and is expressed
as integer row weights passed to the weighted metric functions. Comparisons
between two models use the same draws for both (paired bootstrap).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from .metrics import CATEGORICAL, CONTINUOUS, categorical_scores, continuous_scores


def cluster_draws(groups: ArrayLike, n_boot: int, rng: np.random.Generator) -> tuple[NDArray, NDArray]:
    """Draw cluster multiplicities.

    Parameters
    ----------
    groups : array-like
        Cluster identifier of each row; must not contain missing values.
    n_boot : int
        Number of replicates.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    codes : ndarray, shape (n_rows,)
        Integer cluster code of each row.
    W : ndarray, shape (n_boot, n_clusters)
        Number of times each cluster is drawn in each replicate.
    """
    g = pd.Series(np.asarray(groups, dtype=object))
    if g.isna().any():
        raise ValueError("cluster identifiers contain missing values")
    codes, uniques = pd.factorize(g, sort=False)
    n = len(uniques)
    return codes, rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot)


def _summary(point: float, reps: list[float], ci: float, n_expected: int) -> dict[str, float]:
    arr = np.asarray(reps, dtype=float)
    valid = arr[np.isfinite(arr)]
    frac = valid.size / max(n_expected, 1)
    if np.isfinite(point) and frac < 0.99:
        warnings.warn(f"only {frac:.1%} of bootstrap replicates are defined; interval is conditional", stacklevel=3)
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    return {"point": float(point),
            "low": float(np.quantile(valid, lo)) if valid.size else np.nan,
            "high": float(np.quantile(valid, hi)) if valid.size else np.nan,
            "valid_replicates": int(valid.size)}


def bootstrap_scores(y_true: ArrayLike, score: ArrayLike, groups: ArrayLike, threshold: float, n_boot: int,
                     ci: float, seed: int, binary_score: bool = False, base_rate: float | None = None,
                     probabilistic: bool = True) -> dict[str, dict[str, float]]:
    """Point estimates and percentile cluster-bootstrap intervals.

    Parameters
    ----------
    y_true, score, groups : array-like
        Labels, scores and cluster identifiers (one per row).
    threshold : float
        Decision threshold (``score >= threshold`` is a hail call).
    n_boot : int
        Number of replicates.
    ci : float
        Central interval mass, e.g. 0.95.
    seed : int
        Seed of the bootstrap generator.
    binary_score : bool
        True for yes/no methods (e.g. an AND rule): continuous scores are NaN.
    base_rate : float, optional
        Reference frequency for the Brier skill score.
    probabilistic : bool
        False for scores that are not on a 0-1 scale (e.g. a raw feature used by a
        rule): Brier and BSS are then NaN, AUC and AP are kept.

    Returns
    -------
    dict
        ``{metric: {"point", "low", "high", "valid_replicates"}}``.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(score, dtype=float)
    codes, W = cluster_draws(groups, n_boot, np.random.default_rng(seed))
    point = categorical_scores(y, p, threshold)
    point.update(dict.fromkeys(CONTINUOUS, np.nan) if binary_score else continuous_scores(y, p, base_rate=base_rate))
    reps: dict[str, list[float]] = {k: [] for k in point}
    for r in range(n_boot):
        w = W[r][codes].astype(float)
        for k, v in categorical_scores(y, p, threshold, w).items():
            reps[k].append(v)
        if not binary_score:
            for k, v in continuous_scores(y, p, w, base_rate).items():
                reps[k].append(v)
    if not probabilistic:
        for k in ("brier", "bss"):
            point[k] = np.nan
            reps[k] = []
    return {k: _summary(v, reps[k], ci, n_boot) for k, v in point.items()}


def bootstrap_difference(y_true: ArrayLike, score_a: ArrayLike, thr_a: float, score_b: ArrayLike, thr_b: float,
                         groups: ArrayLike, n_boot: int, ci: float, seed: int, continuous: bool = True) -> dict[str, dict[str, float]]:
    """Paired cluster bootstrap of ``metric(A) - metric(B)`` on the same rows.

    Returns
    -------
    dict
        ``{metric: {"point", "low", "high", "p_a_better"}}`` where ``p_a_better``
        is the fraction of replicates in which the difference favours A
        (for FAR, POFD and Brier, lower is better; for frequency bias, closer
        to 1 is better).
    """
    y = np.asarray(y_true).astype(int)
    pa, pb = np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)
    codes, W = cluster_draws(groups, n_boot, np.random.default_rng(seed))
    keys = list(CATEGORICAL) + (["auc_roc", "ap"] if continuous else [])

    def diff(w: NDArray | None) -> dict[str, float]:
        a = categorical_scores(y, pa, thr_a, w)
        b = categorical_scores(y, pb, thr_b, w)
        if continuous:
            a.update(continuous_scores(y, pa, w))
            b.update(continuous_scores(y, pb, w))
        d = {k: a[k] - b[k] for k in keys}
        d["_bias_closer_to_1"] = abs(b["bias"] - 1.0) - abs(a["bias"] - 1.0)   # > 0: A closer to 1
        return d

    point = diff(None)
    reps = [diff(W[r][codes].astype(float)) for r in range(n_boot)]
    lower_better = {"far", "pofd", "brier"}
    out = {}
    for k in keys:
        arr = np.array([r[k] for r in reps], dtype=float)
        arr = arr[np.isfinite(arr)]
        if k == "bias":
            closer = np.array([r["_bias_closer_to_1"] for r in reps], dtype=float)
            better = closer[np.isfinite(closer)] > 0
        else:
            better = (arr < 0) if k in lower_better else (arr > 0)
        s = _summary(point[k], arr.tolist(), ci, n_boot)
        s["p_a_better"] = float(better.mean()) if arr.size else np.nan
        out[k] = s
    return out


def bootstrap_proportion(success: ArrayLike, n_boot: int, ci: float, seed: int) -> dict[str, float]:
    """Percentile bootstrap of a proportion over independent units (e.g. report-level POD)."""
    s = np.asarray(success, dtype=float)
    rng = np.random.default_rng(seed)
    reps = [s[rng.integers(0, s.size, s.size)].mean() for _ in range(n_boot)] if s.size else []
    return _summary(s.mean() if s.size else np.nan, reps, ci, n_boot)

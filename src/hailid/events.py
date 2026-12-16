"""Event-level aggregation, latitude bands and subsets."""

from __future__ import annotations

import numpy as np
import pandas as pd


def band_labels(edges: list[float]) -> list[str]:
    """Labels such as '(-25, -20]' built from the edges (degrees; south negative)."""
    return [f"({a:g}, {b:g}]" for a, b in zip(edges[:-1], edges[1:])]


def assign_band(lat: pd.Series, edges: list[float]) -> pd.Series:
    """Latitude band of each value.

    Raises
    ------
    ValueError
        If any latitude is missing or outside the edges.
    """
    band = pd.cut(lat, bins=edges, labels=band_labels(edges))
    if band.isna().any():
        raise ValueError(f"{int(band.isna().sum())} latitudes are missing or outside {edges}")
    return band.astype(str)


def family_band(pred: pd.DataFrame, edges: list[float]) -> pd.Series:
    """One band per family (median centroid latitude of its observations), mapped to rows."""
    med = pred.groupby("name")["lat_ct"].median()
    return pred["name"].map(assign_band(med, edges))


def family_table(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per storm family: label, maximum score, median latitude and number of observations.

    A positive family is detected if any of its observations reaches the
    threshold; a negative family is a false alarm if any of its observations
    does. Positive families contain only observations inside the report window,
    whereas negative families contribute their whole tracked lifetime; see
    :func:`window_matched_family_table` for the length-matched sensitivity.
    """
    g = pred.groupby("name", sort=False)
    out = g.agg(label=("label", "first"), score=("score", "max"), lat_ct=("lat_ct", "median"), n_obs=("label", "size"))
    return out.reset_index()


def window_matched_family_table(pred: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Family table in which each negative family is cut to a contiguous window whose
    length is drawn from the positive families' distribution of observation counts.

    Parameters
    ----------
    pred : DataFrame
        Predictions with ``name``, ``timestamp``, ``label``, ``score``, ``lat_ct``.
    seed : int
        Seed for the window lengths and positions.
    """
    rng = np.random.default_rng(seed)
    pos_lengths = pred[pred["label"] == 1].groupby("name").size().to_numpy()
    rows = []
    for name, f in pred.sort_values("timestamp").groupby("name", sort=False):
        label = int(f["label"].iloc[0])
        if label == 0 and len(f) > 1 and pos_lengths.size:
            length = int(min(rng.choice(pos_lengths), len(f)))
            start = int(rng.integers(0, len(f) - length + 1))
            f = f.iloc[start:start + length]
        rows.append({"name": name, "label": label, "score": float(f["score"].max()),
                     "lat_ct": float(f["lat_ct"].median()), "n_obs": len(f)})
    return pd.DataFrame(rows)


def report_detection(pred: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per-report detection for positives: detected if any matched observation reaches the threshold.

    Uses ``id_relatos`` ('a|b', one observation matched to several reports) when
    present, otherwise ``id_relato``.
    """
    col = "id_relatos" if "id_relatos" in pred.columns else "id_relato"
    pos = pred[(pred["label"] == 1) & pred[col].notna()][[col, "score"]]
    if col == "id_relatos":
        pos = pos.assign(id_relato=pos[col].astype(str).str.split("|")).explode("id_relato")
    return pos.groupby("id_relato").agg(score=("score", "max")).assign(detected=lambda d: d["score"] >= threshold).reset_index()


def apply_subset(pred: pd.DataFrame, rule: dict[str, float]) -> pd.DataFrame:
    """Rows satisfying a rule such as ``{'irw_min_max': 228}`` (≤) or ``{'area_km2_min': 1000}`` (≥)."""
    m = np.ones(len(pred), dtype=bool)
    for key, value in rule.items():
        col, kind = key.rsplit("_", 1)
        if kind == "max":
            m &= pred[col].to_numpy() <= value
        elif kind == "min":
            m &= pred[col].to_numpy() >= value
        else:
            raise ValueError(f"Unknown subset rule {key}")
    return pred[m]

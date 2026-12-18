"""EXP-06 (reduced scope): attribution diagnostics for saved models.

All quantities are on the model's raw output scale (log-odds of the hail
class), computed with XGBoost's own TreeSHAP (``pred_contribs`` /
``pred_interactions``, i.e. tree-path-dependent SHAP) and with Accumulated
Local Effects (ALE; Apley and Zhu 2020, J. R. Stat. Soc. B 82, 1059-1086),
which does not assume independent features.

Outputs (``<output_dir>/explain/``):

- ``shap_base_values.csv``   SHAP expected value vs. ln(w P / N) of the final training set
- ``shap_importance.csv``    mean |SHAP| (2024 test set) and gain per feature, run and seed
- ``shap_interactions.csv``  mean |SHAP interaction| for every feature pair, with its rank
- ``shap_values_test_<run>_seed<NN>.csv.gz``  per-observation SHAP values on 2024 for the
                             reference seed (feature values, label, family, expected value),
                             for the dependence plots
- ``ale_1d.csv``             first-order ALE curves (final training set, 2021-2023)
- ``ale_1d_transitions.csv`` per seed and window: the ALE bin with the largest decrease
                             (``interior`` = False when the window holds no interior drop) and
                             the zero crossing inside the window
- ``ale_1d_transitions_across_seeds.csv``  spread of those bins over seeds
- ``split_thresholds.csv``   every split threshold the trees use on the ALE features, with
                             gain and cover (where the model places its cuts)
- ``ale_2d.csv``             second-order (pure interaction) ALE surfaces, with cell counts and
                             a flag for corners of non-empty cells
- ``ale_2d_strength.csv``    variance of the interaction surface relative to that of the model
                             output (a relative magnitude, not a variance share), range on
                             supported corners, number of empty cells
- ``provenance.json``        versions, commit, ABI limits, training hash of every run used

Each loaded model must reproduce its saved 2024 scores (max |diff| <= 1e-5), else the step stops.

Notes for interpretation: the SHAP expected value is cover-weighted over the 2021-2023
training set and includes XGBoost's ``base_score``; it is neither the mean model output
nor ln(w P / N) by construction (both are written next to it). Transition locations are
resolved only to an ALE bin; their variability is given by the ten seeds (refitted
models), not by a bootstrap. Not included (declared as limitations): interventional SHAP
with an explicit background sample; a refit bootstrap of transition locations.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import xgboost as xgb

from .data import read_csv_name_as_text
from .protocol import partitions

Predict = Callable[[pd.DataFrame], np.ndarray]


# ----------------------------------------------------------------------------- ALE
def _edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile bin edges of the finite values of ``x`` (duplicates removed)."""
    e = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, 1, n_bins + 1)))
    if e.size < 2:
        raise ValueError("feature has fewer than two distinct values")
    return e


def _bin_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin k (1..K) for x in (edges[k-1], edges[k]]; the minimum goes to bin 1."""
    return np.clip(np.searchsorted(edges, x, side="left"), 1, edges.size - 1)


def ale_1d_parts(predict: Predict, X: pd.DataFrame, feature: str, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-row local differences for a first-order ALE.

    Returns
    -------
    edges, k, delta, x
        Bin edges; bin index of each used row; f(upper edge) - f(lower edge) for that row;
        the feature values. Rows with a missing value of ``feature`` have ``k`` = 0 and
        ``delta`` = NaN.
    """
    x = X[feature].to_numpy(float)
    ok = np.isfinite(x)
    edges = _edges(x, n_bins)
    k = np.zeros(x.size, dtype=int)
    k[ok] = _bin_index(x[ok], edges)
    lo, hi = X.loc[ok].copy(), X.loc[ok].copy()
    lo[feature] = edges[k[ok] - 1]
    hi[feature] = edges[k[ok]]
    delta = np.full(x.size, np.nan)
    delta[ok] = predict(hi) - predict(lo)
    return edges, k, delta, x


def ale_1d_from_parts(edges: np.ndarray, k: np.ndarray, delta: np.ndarray, x: np.ndarray,
                      weights: np.ndarray | None = None) -> pd.DataFrame:
    """Centred first-order ALE at the bin edges from per-row differences (optionally weighted rows).

    The curve is centred so that its value, interpolated at each row's own feature
    value, averages to zero over the rows. Unlike centring on bin midpoints (ALEPlot),
    this stays correct when many rows sit exactly at the minimum (e.g. ``glm_sum`` = 0).
    """
    w = np.ones(k.size) if weights is None else np.asarray(weights, float)
    use = k > 0
    K = edges.size - 1
    n = np.bincount(k[use], weights=w[use], minlength=K + 1)[1:]
    s = np.bincount(k[use], weights=(w * np.nan_to_num(delta))[use], minlength=K + 1)[1:]
    mean = np.divide(s, n, out=np.zeros(K), where=n > 0)
    ale = np.concatenate([[0.0], np.cumsum(mean)])
    centre = np.sum(w[use] * np.interp(x[use], edges, ale)) / np.sum(w[use])
    return pd.DataFrame({"x": edges, "ale": ale - centre, "n_bin": np.concatenate([[0.0], n])})


def ale_1d(predict: Predict, X: pd.DataFrame, feature: str, n_bins: int = 40) -> pd.DataFrame:
    """First-order ALE of ``feature`` (log-odds), centred to zero mean over the data."""
    return ale_1d_from_parts(*ale_1d_parts(predict, X, feature, n_bins))


def ale_2d(predict: Predict, X: pd.DataFrame, f1: str, f2: str, n1: int = 10, n2: int = 10) -> tuple[pd.DataFrame, np.ndarray]:
    """Second-order ALE: the pure interaction effect of (f1, f2), main effects removed.

    Returns the surface on the bin-edge grid (long format) and the surface value
    evaluated at each used row (NaN for rows missing f1 or f2).
    """
    x1, x2 = X[f1].to_numpy(float), X[f2].to_numpy(float)
    ok = np.isfinite(x1) & np.isfinite(x2)
    e1, e2 = _edges(x1[ok], n1), _edges(x2[ok], n2)
    K, L = e1.size - 1, e2.size - 1
    k = _bin_index(x1[ok], e1)
    l = _bin_index(x2[ok], e2)
    base = X.loc[ok]
    preds = {}
    for a in (0, 1):
        for b in (0, 1):
            Z = base.copy()
            Z[f1] = e1[k - 1 + a]
            Z[f2] = e2[l - 1 + b]
            preds[(a, b)] = predict(Z)
    d = preds[(1, 1)] - preds[(0, 1)] - preds[(1, 0)] + preds[(0, 0)]
    cell = (k - 1) * L + (l - 1)
    n = np.bincount(cell, minlength=K * L).reshape(K, L).astype(float)
    s = np.bincount(cell, weights=d, minlength=K * L).reshape(K, L)
    dmean = np.divide(s, n, out=np.full((K, L), np.nan), where=n > 0)
    if np.isnan(dmean).any():                                   # empty cells: nearest non-empty cell (index distance)
        filled = np.argwhere(~np.isnan(dmean))
        for i, j in np.argwhere(np.isnan(dmean)):
            near = filled[np.argmin(np.abs(filled - [i, j]).sum(axis=1))]
            dmean[i, j] = dmean[tuple(near)]
    g = np.zeros((K + 1, L + 1))
    g[1:, 1:] = np.cumsum(np.cumsum(dmean, axis=0), axis=1)
    # remove what is left of the main effects (Apley & Zhu 2020, eq. 13-14)
    dk = g[1:, :] - g[:-1, :]                                   # (K, L+1) differences along f1 at each f2 edge
    cell_k = n.sum(axis=1)
    m1 = np.concatenate([[0.0], np.cumsum(np.divide(((dk[:, :-1] + dk[:, 1:]) / 2 * n).sum(axis=1), cell_k,
                                                     out=np.zeros(K), where=cell_k > 0))])
    dl = g[:, 1:] - g[:, :-1]                                   # (K+1, L)
    cell_l = n.sum(axis=0)
    m2 = np.concatenate([[0.0], np.cumsum(np.divide(((dl[:-1, :] + dl[1:, :]) / 2 * n).sum(axis=0), cell_l,
                                                     out=np.zeros(L), where=cell_l > 0))])
    f12 = g - m1[:, None] - m2[None, :]
    corner_mean = (f12[:-1, :-1] + f12[1:, :-1] + f12[:-1, 1:] + f12[1:, 1:]) / 4
    f12 -= np.sum(n * corner_mean) / n.sum()
    supported = np.zeros((K + 1, L + 1), dtype=bool)            # corners of non-empty cells
    for i, j in np.argwhere(n > 0):
        supported[i:i + 2, j:j + 2] = True
    n_cell = np.zeros((K + 1, L + 1))
    n_cell[1:, 1:] = n                                            # count of the cell whose upper corner this is
    grid = pd.DataFrame([(e1[i], e2[j], f12[i, j], n_cell[i, j], supported[i, j]) for i in range(K + 1) for j in range(L + 1)],
                        columns=[f1, f2, "ale", "n_cell_below_left", "supported"])
    grid.attrs["n_empty_cells"] = int((n == 0).sum())
    grid.attrs["n_cells"] = int(n.size)
    # at_rows: the mean of the four corners of each row's cell (piecewise constant, not interpolated)
    at_rows = np.full(len(X), np.nan)
    at_rows[np.flatnonzero(ok)] = corner_mean[k - 1, l - 1] - np.sum(n * corner_mean) / n.sum()
    return grid, at_rows


def transition_points(curve: pd.DataFrame, lo: float, hi: float) -> dict[str, float]:
    """The ALE bin with the largest decrease inside [lo, hi], and zero crossings inside the window.

    The curve is piecewise linear between bin edges, so a drop can only be located to
    a bin. The result is that bin, ``(drop_bin_lo, drop_bin_hi]``, with its decrease
    (log-odds), the bin width, the decrease per unit of the feature (``drop_per_unit``;
    the largest decrease favours wide bins, so read it with this) and the decrease relative
    to the curve's full range. It is NaN, with
    ``interior`` = False, when the window holds no decrease or the largest decrease is
    in the first or last bin of the window (the drop may lie outside it).
    ``zero_crossing_x``: last downward crossing of zero inside the window (NaN if none);
    it depends on how the curve is centred and is not a physical threshold.
    """
    x, y = curve["x"].to_numpy(float), curve["ale"].to_numpy(float)
    nan = {"drop_bin_lo": math.nan, "drop_bin_hi": math.nan, "drop_bin_mid": math.nan, "drop_logodds": math.nan,
           "drop_bin_width": math.nan, "drop_per_unit": math.nan, "drop_relative_to_range": math.nan, "interior": False, "n_bins_in_window": 0, "zero_crossing_x": math.nan}
    inside = np.flatnonzero((x[1:] > lo) & (x[:-1] < hi)) + 1      # bins (x[k-1], x[k]] overlapping the window
    out = dict(nan, n_bins_in_window=int(inside.size))
    cross = [x[j] + (x[j + 1] - x[j]) * y[j] / (y[j] - y[j + 1]) for j in range(len(y) - 1) if y[j] > 0 and y[j + 1] <= 0]
    cross = [c for c in cross if lo <= c <= hi]
    out["zero_crossing_x"] = float(cross[-1]) if cross else math.nan
    if inside.size == 0:
        return out
    d = y[inside] - y[inside - 1]
    j = int(np.argmin(d))
    if d[j] >= 0:
        return out
    kb = int(inside[j])
    span = float(np.ptp(y))
    width = float(x[kb] - x[kb - 1])
    out.update({"drop_logodds": float(d[j]), "drop_bin_width": width,
                "drop_per_unit": float(-d[j] / width) if width > 0 else math.nan, "drop_relative_to_range": float(-d[j] / span) if span > 0 else math.nan,
                "interior": bool(0 < j < inside.size - 1)})
    if out["interior"]:
        out.update({"drop_bin_lo": float(x[kb - 1]), "drop_bin_hi": float(x[kb]), "drop_bin_mid": float((x[kb - 1] + x[kb]) / 2)})
    return out


def split_thresholds(booster: xgb.Booster, features: list[str]) -> pd.DataFrame:
    """Every split threshold the ensemble uses on ``features``, with the split's gain and cover."""
    t = booster.trees_to_dataframe()
    t = t[t["Feature"].isin(features)]
    return t[["Feature", "Split", "Gain", "Cover"]].rename(columns=str.lower).rename(columns={"split": "threshold"}).reset_index(drop=True)


# ----------------------------------------------------------------------------- SHAP
def shap_values(booster: xgb.Booster, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Tree-path-dependent SHAP values (rows x features) and the expected value, in log-odds."""
    c = booster.predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)
    return c[:, :-1], float(c[0, -1])


def shap_interaction_strength(booster: xgb.Booster, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |phi_ij + phi_ji| for every feature pair (log-odds), ranked."""
    inter = booster.predict(xgb.DMatrix(X, missing=np.nan), pred_interactions=True)[:, :-1, :-1]
    feats = list(X.columns)
    rows = [{"f1": feats[i], "f2": feats[j], "mean_abs_interaction": float(np.abs(inter[:, i, j] + inter[:, j, i]).mean())}
            for i in range(len(feats)) for j in range(i + 1, len(feats))]
    out = pd.DataFrame(rows).sort_values("mean_abs_interaction", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out["n_pairs"] = len(out)
    return out


# ----------------------------------------------------------------------------- driver
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def explain(cfg: dict[str, Any], only: list[str] | None = None, seeds: list[int] | None = None) -> dict[str, pd.DataFrame]:
    """Run the EXP-06 diagnostics configured under ``experiments.explain`` on saved models.

    ``only`` restricts the jobs to these run ids; ``seeds`` overrides the configured seeds
    (the first one is the reference seed for the per-row SHAP file). A run restricted by
    either goes to ``explain/partial/`` so that it never overwrites the full tables.
    """
    from .data import ABI_LIMITS
    from .experiments import CODE_DIR, _check_hash, _run_dir, _write_json, load_dataset, prepare_run   # avoid an import cycle
    from .provenance import record

    spec = cfg["experiments"]["explain"]
    partial = bool(only) or seeds is not None
    out = Path(cfg["output_dir"]) / "explain" / ("partial" if partial else "")
    out.mkdir(parents=True, exist_ok=True)
    runs = {r["id"]: r for r in cfg["experiments"]["grid"]}
    seeds = list(seeds) if seeds is not None else list(spec.get("seeds", cfg["seeds"]))
    jobs = [j for j in spec["jobs"] if not only or j["run"] in only]
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in ("shap_base_values", "shap_importance", "shap_interactions",
                                                            "ale_1d", "ale_1d_transitions", "ale_2d", "ale_2d_strength",
                                                            "split_thresholds")}
    prov = {"provenance": record(cfg, CODE_DIR), "abi_limits": ABI_LIMITS, "seeds": seeds, "partial": partial, "runs": {}}
    cache: dict[str, pd.DataFrame] = {}
    for job in jobs:
        run = runs[job["run"]]
        if run["dataset"] not in cache:
            cache[run["dataset"]] = load_dataset(cfg, run["dataset"])
        df = cache[run["dataset"]]
        feats, mask = prepare_run(df, cfg, run)
        if run.get("rescale_pos_weight") or run.get("negative_subsample"):
            raise NotImplementedError(f"explain: run {run['id']} uses rescale_pos_weight/negative_subsample, "
                                      "whose training set and weights explain() does not rebuild")
        parts, _ = partitions(df, cfg["protocol"], train_mask=mask)
        Xtr, Xte = parts["final"][feats].reset_index(drop=True), parts["test"][feats].reset_index(drop=True)
        id_te = parts["test"][["name", "timestamp", "label"]].reset_index(drop=True)
        w = float(cfg["hyperparameters"][run["hparams"]]["scale_pos_weight"])
        P, N = int(parts["final"]["label"].sum()), int((parts["final"]["label"] == 0).sum())
        rng = np.random.default_rng(int(spec.get("sample_seed", 0)))
        sample = Xte.iloc[rng.choice(len(Xte), size=min(int(spec.get("interaction_sample", 5000)), len(Xte)), replace=False)]
        split_feats = sorted(set(job.get("ale_1d", [])) | {f for pair in job.get("ale_2d", []) for f in pair})
        for seed in seeds:
            rdir = _run_dir(cfg, run["id"], seed)
            meta = json.loads((rdir / "run.json").read_text())
            _check_hash(cfg, meta, rdir)
            booster = xgb.Booster()
            booster.load_model(str(rdir / "model.json"))
            if list(booster.feature_names or feats) != feats:
                raise RuntimeError(f"{rdir}: model features {booster.feature_names} differ from the run's {feats}")

            def predict(Z: pd.DataFrame, _b: xgb.Booster = booster) -> np.ndarray:
                return _b.predict(xgb.DMatrix(Z[feats], missing=np.nan), output_margin=True)

            # integrity: the loaded model must reproduce the saved 2024 scores, row by row
            saved = read_csv_name_as_text(str(rdir / "test_predictions.csv.gz"), usecols=["name", "timestamp", "score"])
            same_order = len(saved) == len(id_te) and (saved["name"].to_numpy() == id_te["name"].to_numpy()).all() \
                and (pd.to_datetime(saved["timestamp"]).to_numpy() == pd.to_datetime(id_te["timestamp"]).to_numpy()).all()
            if not same_order:
                raise RuntimeError(f"{rdir}: saved test predictions are not in the order of the rebuilt test partition")
            gap = float(np.max(np.abs(_sigmoid(predict(Xte)) - saved["score"].to_numpy(float))))
            if gap > 1e-5:
                raise RuntimeError(f"{rdir}: loaded model does not reproduce the saved scores (max |diff| = {gap:.2e})")

            tag = {"run": run["id"], "seed": seed}
            sv_te, ev_ = shap_values(booster, Xte)
            margin_tr = predict(Xtr)
            base_score = float(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))
            tables["shap_base_values"].append(pd.DataFrame([{**tag, "expected_value_logodds": ev_,
                                                             "base_score_prob": base_score,
                                                             "base_score_logodds": math.log(base_score / (1 - base_score)),
                                                             "mean_margin_train": float(margin_tr.mean()),
                                                             "ln_wP_over_N": math.log(w * P / N), "scale_pos_weight": w,
                                                             "P_train": P, "N_train": N,
                                                             "ln_P_over_N_unweighted": math.log(P / N),
                                                             "max_abs_diff_saved_scores": gap}]))
            if seed == seeds[0]:
                per_row = pd.concat([id_te, Xte, pd.DataFrame(sv_te, columns=[f"shap_{f}" for f in feats])], axis=1)
                per_row.assign(expected_value_logodds=ev_).to_csv(out / f"shap_values_test_{run['id']}_seed{seed:02d}.csv.gz", index=False)
            gain = pd.Series(booster.get_score(importance_type="gain"))
            tables["shap_importance"].append(pd.DataFrame({**tag, "feature": feats, "mean_abs_shap_test": np.abs(sv_te).mean(axis=0),
                                                           "gain": [float(gain.get(f, 0.0)) for f in feats]}))
            tables["shap_interactions"].append(shap_interaction_strength(booster, sample).assign(**tag))
            tables["split_thresholds"].append(split_thresholds(booster, split_feats).assign(**tag))

            for f in job.get("ale_1d", []):
                curve = ale_1d_from_parts(*ale_1d_parts(predict, Xtr, f, int(spec.get("ale_bins_1d", 40))))
                tables["ale_1d"].append(curve.assign(**tag, feature=f))
                windows = spec.get("transition_windows", {}).get(f, {})
                if windows:
                    tables["ale_1d_transitions"].append(pd.DataFrame(
                        [{**tag, "feature": f, "window": wn, "lo": lo, "hi": hi, **transition_points(curve, lo, hi)}
                         for wn, (lo, hi) in windows.items()]))

            for f1, f2 in job.get("ale_2d", []):
                grid, at_rows = ale_2d(predict, Xtr, f1, f2, int(spec.get("ale_bins_2d", 10)), int(spec.get("ale_bins_2d", 10)))
                tables["ale_2d"].append(grid.rename(columns={f1: "x1", f2: "x2"}).assign(**tag, f1=f1, f2=f2))
                used = np.isfinite(at_rows)
                tables["ale_2d_strength"].append(pd.DataFrame([{**tag, "f1": f1, "f2": f2,
                                                                "var_interaction": float(np.var(at_rows[used])),
                                                                "var_model_output": float(np.var(margin_tr[used])),
                                                                "interaction_relative_variance": float(np.var(at_rows[used]) / np.var(margin_tr[used])),
                                                                "range_interaction_supported": float(np.ptp(grid.loc[grid["supported"], "ale"])),
                                                                "n_empty_cells": grid.attrs["n_empty_cells"],
                                                                "n_cells": grid.attrs["n_cells"]}]))
            prov["runs"].setdefault(run["id"], {})[f"seed{seed:02d}"] = meta.get("training_hash")
            print(f"[explain] {run['id']} seed={seed} expected value={ev_:+.3f} (base_score {base_score:.3f}; "
                  f"ln wP/N = {math.log(w * P / N):+.3f}); saved scores reproduced to {gap:.1e}", flush=True)
    result = {k: pd.concat(v, ignore_index=True) for k, v in tables.items() if v}
    for k, v in result.items():
        v.to_csv(out / f"{k}.csv", index=False)
    if "shap_importance" in result:
        result["shap_importance"].groupby(["run", "feature"])[["mean_abs_shap_test", "gain"]].agg(["mean", "std"]) \
            .to_csv(out / "shap_importance_across_seeds.csv")
    if "ale_1d_transitions" in result:
        t = result["ale_1d_transitions"]
        rows = []
        for (r, f, wdw), g in t.groupby(["run", "feature", "window"], sort=True):
            gi = g[g["interior"].astype(bool)]
            rows.append({"run": r, "feature": f, "window": wdw, "n_seeds": len(g), "n_interior": len(gi),
                         "drop_bin_mid_median": gi["drop_bin_mid"].median(),
                         "drop_bin_mid_min": gi["drop_bin_mid"].min(),
                         "drop_bin_mid_max": gi["drop_bin_mid"].max(),
                         "drop_bin_width_median": gi["drop_bin_width"].median(),
                         "drop_logodds_median": gi["drop_logodds"].median(),
                         "drop_per_unit_median": gi["drop_per_unit"].median(),
                         "drop_relative_to_range_median": gi["drop_relative_to_range"].median()})
        summ = pd.DataFrame(rows)
        summ.to_csv(out / "ale_1d_transitions_across_seeds.csv", index=False)
        result["ale_1d_transitions_across_seeds"] = summ
    _write_json(out / "provenance.json", prov)
    return result

"""EXP-06: ALE and SHAP diagnostics."""

import json

import numpy as np
import pandas as pd
import pytest

from hailid.cli import main
from hailid.data import read_csv_name_as_text
from hailid.explain import ale_1d, ale_2d, transition_points


def _reference_ale_1d(f, X, feature, n_bins):
    """Literal loop implementation (uncentred ALE at the edges), for comparison."""
    x = X[feature].to_numpy(float)
    ok = np.isfinite(x)
    edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, n_bins + 1)))
    acc, out = 0.0, [0.0]
    for k in range(1, edges.size):
        inb = ok & (x > edges[k - 1]) & (x <= edges[k]) if k > 1 else ok & (x >= edges[0]) & (x <= edges[1])
        if inb.any():
            lo, hi = X[inb].copy(), X[inb].copy()
            lo[feature], hi[feature] = edges[k - 1], edges[k]
            acc += float(np.mean(f(hi) - f(lo)))
        out.append(acc)
    return edges, np.array(out)


def test_ale_matches_reference_with_ties_point_mass_and_nan():
    rng = np.random.default_rng(1)
    n = 6000
    X = pd.DataFrame({"a": np.where(rng.random(n) < 0.5, 0.0, rng.exponential(30, n).round()),   # 50 % at the minimum
                      "b": rng.normal(220, 6, n)})
    X.loc[rng.choice(n, 200, replace=False), "b"] = np.nan
    f = lambda Z: (np.log1p(Z["a"].to_numpy()) * 0.4 - 0.1 * np.nan_to_num(Z["b"].to_numpy() - 220)
                   + 0.01 * Z["a"].to_numpy() * np.nan_to_num(Z["b"].to_numpy() - 220))
    for feat in ("a", "b"):
        edges, ref = _reference_ale_1d(f, X, feat, 25)
        got = ale_1d(f, X, feat, 25)
        assert np.allclose(got["x"], edges)
        assert np.allclose(np.diff(got["ale"]), np.diff(ref), atol=1e-12)          # same local effects
        xs = X[feat].to_numpy(float)
        ok = np.isfinite(xs)
        assert abs(np.mean(np.interp(xs[ok], got["x"], got["ale"]))) < 1e-9       # centred over the rows themselves


def test_ale_recovers_known_effects():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(0, 1, 4000), "b": rng.uniform(0, 1, 4000)})
    X["c"] = X["a"] + rng.normal(0, 0.05, 4000)          # strongly correlated with a, no effect
    f = lambda Z: 2.0 * Z["a"].to_numpy() + np.where(Z["b"].to_numpy() > 0.6, -1.0, 0.0) + 3.0 * Z["a"].to_numpy() * Z["b"].to_numpy()
    a = ale_1d(f, X, "a", 20)
    slope = np.polyfit(a["x"], a["ale"], 1)[0]
    assert slope == pytest.approx(2.0 + 3.0 * 0.5, abs=0.15)            # main effect of a (+ interaction averaged over b)
    c = ale_1d(f, X, "c", 20)
    assert np.ptp(c["ale"]) < 1e-9                                        # ALE gives no effect to an unused correlated feature
    grid, at_rows = ale_2d(f, X, "a", "b", 10, 10)
    pure = 3.0 * (X["a"] - X["a"].mean()) * (X["b"] - X["b"].mean())
    assert np.corrcoef(at_rows, pure)[0, 1] > 0.95                        # recovers the a*b interaction
    assert grid.attrs["n_empty_cells"] == 0 and grid["supported"].all()
    g2, r2 = ale_2d(lambda Z: Z["a"].to_numpy() + Z["b"].to_numpy(), X, "a", "b", 10, 10)
    assert np.abs(g2["ale"]).max() < 1e-9 and np.nanvar(r2) < 1e-12      # additive model: no interaction


def test_transition_points_locate_or_refuse():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"t": rng.normal(218, 6, 20000)})
    step = ale_1d(lambda Z: np.where(Z["t"].to_numpy() > 214.0, -1.0, 0.0), X, "t", 40)
    hit = transition_points(step, 205, 222)
    assert hit["interior"] and hit["drop_bin_lo"] < 214.0 <= hit["drop_bin_hi"]
    assert hit["drop_logodds"] == pytest.approx(-1.0, abs=0.05) and hit["drop_relative_to_range"] > 0.9
    assert hit["drop_bin_width"] == pytest.approx(hit["drop_bin_hi"] - hit["drop_bin_lo"])
    assert hit["drop_per_unit"] == pytest.approx(-hit["drop_logodds"] / hit["drop_bin_width"])
    assert abs(hit["zero_crossing_x"] - 214.0) <= hit["drop_bin_hi"] - hit["drop_bin_lo"]
    away = transition_points(step, 221, 233)                               # step outside the window
    assert not away["interior"] and np.isnan(away["drop_bin_mid"])
    flat = transition_points(ale_1d(lambda Z: np.zeros(len(Z)), X, "t", 40), 205, 233)
    assert not flat["interior"] and np.isnan(flat["drop_bin_mid"]) and np.isnan(flat["drop_logodds"])


def test_explain_command(synthetic_project):
    cfg = str(synthetic_project / "cfg.yaml")
    main(["run", "--config", cfg, "--only", "resc__H_resc,resc__H_resc__sum_to_density"])
    p = synthetic_project / "cfg.yaml"
    p.write_text(p.read_text().replace("interaction_sample: 5000", "interaction_sample: 300"))
    main(["explain", "--config", cfg])
    out = synthetic_project / "results" / "explain"
    base = pd.read_csv(out / "shap_base_values.csv")
    assert len(base) == 4 and np.isfinite(base["expected_value_logodds"]).all()
    assert (base["max_abs_diff_saved_scores"] < 1e-5).all() and base["base_score_prob"].between(0, 1).all()
    sv = read_csv_name_as_text(str(out / "shap_values_test_resc__H_resc_seed00.csv.gz"))
    shap_cols = [c for c in sv.columns if c.startswith("shap_")]
    assert len(shap_cols) == 17 and {"name", "label", "cphase_min"} <= set(sv.columns)
    saved = read_csv_name_as_text(str(synthetic_project / "results" / "runs" / "resc__H_resc" / "seed00" / "test_predictions.csv.gz"))
    prob = 1 / (1 + np.exp(-(sv[shap_cols].sum(axis=1) + sv["expected_value_logodds"])))
    assert (sv["name"].to_numpy() == saved["name"].to_numpy()).all()
    assert np.max(np.abs(prob.to_numpy() - saved["score"].to_numpy())) < 1e-5   # efficiency, against the saved scores
    imp = pd.read_csv(out / "shap_importance.csv")
    assert set(imp["feature"]) >= {"cphase_min", "glm_sum", "lat_ct"} and (imp["mean_abs_shap_test"] >= 0).all()
    tr = pd.read_csv(out / "ale_1d_transitions.csv")
    assert set(tr["window"]) == {"near_214K", "near_227K"} and tr["interior"].dtype == bool
    assert tr.loc[~tr["interior"], "drop_bin_mid"].isna().all()           # no boundary value reported as a transition
    assert (out / "ale_1d_transitions_across_seeds.csv").exists()
    st = pd.read_csv(out / "ale_2d_strength.csv")
    assert set(zip(st["f1"], st["f2"])) == {("glm_sum", "lat_ct"), ("cphase_min", "irw_mean"), ("glm_density", "lat_ct")}
    assert (st["interaction_relative_variance"] >= 0).all() and (st["n_empty_cells"] <= st["n_cells"]).all()
    sp = pd.read_csv(out / "split_thresholds.csv")
    assert {"feature", "threshold", "gain", "run", "seed"} <= set(sp.columns)
    inter = pd.read_csv(out / "shap_interactions.csv")
    assert inter.groupby(["run", "seed"])["rank"].min().eq(1).all()
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["abi_limits"]["bt_max"] == 330.0 and prov["runs"]["resc__H_resc"]["seed00"]

    main(["explain", "--config", cfg, "--only", "resc__H_resc", "--seeds", "1"])    # --only / --seeds are honoured
    part = out / "partial"
    base = pd.read_csv(part / "shap_base_values.csv")
    assert set(base["run"]) == {"resc__H_resc"} and set(base["seed"]) == {1}
    assert (part / "shap_values_test_resc__H_resc_seed01.csv.gz").exists()
    assert json.loads((part / "provenance.json").read_text())["partial"] is True
    assert len(pd.read_csv(out / "shap_base_values.csv")) == 4            # the full outputs are left alone
    summ = pd.read_csv(out / "ale_1d_transitions_across_seeds.csv")
    assert (summ["n_seeds"] == 2).all() and {"drop_per_unit_median", "drop_bin_width_median"} <= set(summ.columns)

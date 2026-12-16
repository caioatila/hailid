import numpy as np
import pandas as pd
import pytest

from hailid.bootstrap import bootstrap_difference, bootstrap_scores, cluster_draws
from hailid.config import load_config
from hailid.data import add_glm_density, assert_same_rows, attach_negative_sources, load_split
from hailid.events import (apply_subset, assign_band, family_band, family_table, report_detection,
                           window_matched_family_table)
from hailid.experiments import load_dataset, prepare_run
from hailid.metrics import categorical_scores


def test_glm_nan_becomes_zero_and_density(synthetic_project):
    df = load_split(str(synthetic_project / "train_resc.csv"), glm_nan_means_zero=True)
    assert df["glm_sum"].isna().sum() == 0
    d = add_glm_density(df)
    row = d.iloc[0]
    assert row["glm_density"] == pytest.approx(row["glm_sum"] / (row["area_km2"] * 10))
    assert row["area_km2"] == 4 * row["count"]


def test_glm_nan_kept_when_requested(synthetic_project):
    raw = pd.read_csv(synthetic_project / "train_resc.csv")
    df = load_split(str(synthetic_project / "train_resc.csv"), glm_nan_means_zero=False)
    assert df["glm_sum"].isna().sum() == raw["glm_sum"].isna().sum()


def test_glm_outage_scan_keeps_nan(tmp_path):
    rows = [{"name": f"f{i}", "timestamp": "2022-01-01T18:00:00Z", "label": 0, "count": 10,
             "glm_mean": np.nan, "glm_max": np.nan, "glm_sum": np.nan} for i in range(25)]
    rows.append({"name": "g", "timestamp": "2022-01-01T18:10:00Z", "label": 0, "count": 10,
                 "glm_mean": np.nan, "glm_max": np.nan, "glm_sum": np.nan})
    pd.DataFrame(rows).to_csv(tmp_path / "x.csv", index=False)
    flagged_only = load_split(str(tmp_path / "x.csv"), glm_outage_min_polygons=20)
    assert flagged_only["glm_outage"].sum() == 25 and flagged_only["glm_sum"].notna().all()   # default: flag, still 0
    df = load_split(str(tmp_path / "x.csv"), glm_outage_min_polygons=20, glm_outage_keep_nan=True)
    assert df.loc[df["name"] != "g", "glm_sum"].isna().all()          # outage scan: NaN kept
    assert df.loc[df["name"] == "g", "glm_sum"].iloc[0] == 0.0         # isolated polygon: 0 flashes


def test_name_read_as_string(tmp_path):
    pd.DataFrame({"name": ["007", "7", "NA"], "timestamp": ["2022-01-01T00:00:00Z"] * 3, "label": [0, 0, 1],
                  "count": [1, 1, 1], "glm_mean": [1.0] * 3, "glm_max": [1.0] * 3, "glm_sum": [1.0] * 3}).to_csv(tmp_path / "n.csv", index=False)
    df = load_split(str(tmp_path / "n.csv"))
    assert list(df["name"]) == ["007", "7", "NA"]


def test_missing_values_still_detected_in_other_columns(tmp_path):
    (tmp_path / "m.csv").write_text("name,timestamp,label,count,glm_mean,glm_max,glm_sum,cphase_min\n"
                                     "NA,2022-01-01T00:00:00Z,0,1,,,,NA\n"
                                     "b,2022-01-01T00:00:00Z,0,1,1,1,1,\n")
    df = load_split(str(tmp_path / "m.csv"), glm_nan_means_zero=False)
    assert df["name"].tolist() == ["NA", "b"]
    assert df["cphase_min"].isna().all() and df.loc[0, "glm_sum"] != df.loc[0, "glm_sum"]
    assert df["cphase_min"].dtype.kind == "f"


def test_unknown_negative_source_raises(synthetic_project):
    df = load_split(str(synthetic_project / "train_resc.csv"))
    src = pd.read_csv(synthetic_project / "negative_sources.csv").iloc[1:]
    src.to_csv(synthetic_project / "partial.csv", index=False)
    with pytest.raises(ValueError, match="no source"):
        attach_negative_sources(df, str(synthetic_project / "partial.csv"))


def test_dataset_versions_have_same_rows(synthetic_project):
    a = load_split(str(synthetic_project / "test_nan.csv"))
    b = load_split(str(synthetic_project / "test_resc.csv"))
    assert_same_rows(a, b, "test")
    with pytest.raises(ValueError):
        assert_same_rows(a, b.iloc[1:], "test")


def test_family_table_and_report_detection():
    p = pd.DataFrame({"name": ["a", "a", "b", "c"], "label": [1, 1, 0, 1], "score": [0.2, 0.9, 0.95, 0.1],
                      "lat_ct": [-20, -21, -10, -30], "id_relato": [7, 7, np.nan, 8]})
    fam = family_table(p).set_index("name")
    assert fam.loc["a", "score"] == 0.9 and fam.loc["a", "n_obs"] == 2
    rep = report_detection(p, 0.5).set_index("id_relato")
    assert bool(rep.loc[7, "detected"]) and not bool(rep.loc[8, "detected"])


def test_window_matched_negatives_are_shortened():
    t = pd.date_range("2024-01-01", periods=20, freq="10min", tz="UTC")
    p = pd.DataFrame({"name": ["pos"] * 2 + ["neg"] * 18, "timestamp": t, "label": [1] * 2 + [0] * 18,
                      "score": np.linspace(0, 1, 20), "lat_ct": -20.0})
    w = window_matched_family_table(p, seed=0).set_index("name")
    assert w.loc["neg", "n_obs"] == 2 and w.loc["pos", "n_obs"] == 2


def test_bands_per_family_and_explicit_labels():
    lat = pd.Series([-30.0, -22.0, -15.0, -5.0])
    assert list(assign_band(lat, [-60, -25, -20, -10, 15])) == ["(-60, -25]", "(-25, -20]", "(-20, -10]", "(-10, 15]"]
    with pytest.raises(ValueError):
        assign_band(pd.Series([-70.0]), [-60, -25, -20, -10, 15])
    p = pd.DataFrame({"name": ["a", "a", "a"], "lat_ct": [-24.0, -26.0, -26.5]})
    assert set(family_band(p, [-60, -25, -20, -10, 15])) == {"(-60, -25]"}       # one band per family


def test_subsets():
    p = pd.DataFrame({"irw_min": [220, 229], "area_km2": [500, 2000]})
    assert len(apply_subset(p, {"irw_min_max": 228})) == 1
    assert len(apply_subset(p, {"area_km2_min": 1000})) == 1


def test_cluster_bootstrap_matches_brute_force_family_resampling():
    rng = np.random.default_rng(0)
    fam = np.repeat(np.arange(40), rng.integers(1, 6, 40))
    y = (pd.Series(fam).map(dict(enumerate(rng.integers(0, 2, 40)))).to_numpy())
    p = np.clip(0.3 * y + rng.random(fam.size) * 0.7, 0, 1)
    codes, W = cluster_draws(fam, 5, np.random.default_rng(1))
    for r in range(5):
        drawn = np.repeat(np.arange(40), W[r])                       # explicit list of drawn families
        rows = np.concatenate([np.where(fam == f)[0] for f in drawn])
        brute = categorical_scores(y[rows], p[rows], 0.5)["csi"]
        weighted = categorical_scores(y, p, 0.5, W[r][codes])["csi"]
        assert brute == pytest.approx(weighted)


def test_bootstrap_interval_contains_point_and_rejects_nan_groups():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(300), 3)
    y = np.repeat(rng.integers(0, 2, 300), 3)
    p = np.clip(y * 0.4 + rng.random(900) * 0.6, 0, 1)
    out = bootstrap_scores(y, p, groups, 0.5, 200, 0.95, seed=1)
    for k in ("csi", "pod", "auc_roc"):
        assert out[k]["low"] <= out[k]["point"] <= out[k]["high"]
    with pytest.raises(ValueError):
        bootstrap_scores(y, p, np.where(groups == 0, None, groups), 0.5, 10, 0.95, seed=1)


def test_paired_difference_of_identical_models_is_zero():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(100), 2); y = np.repeat(rng.integers(0, 2, 100), 2); p = rng.random(200)
    d = bootstrap_difference(y, p, 0.5, p, 0.5, g, 50, 0.95, seed=0)
    assert d["csi"]["point"] == 0 and d["csi"]["low"] == 0 and d["csi"]["high"] == 0


def test_negative_filter_only_restricts_training(synthetic_project):
    cfg = load_config(synthetic_project / "cfg.yaml")
    df = load_dataset(cfg, "rescued")
    feats, mask = prepare_run(df, cfg, {"negatives": ["hard"], "drop_features": ["lat_ct"]})
    assert "lat_ct" not in feats
    assert set(df.loc[mask & (df["label"] == 0), "neg_source"]) == {"hard"}


def test_bias_better_means_closer_to_one():
    rng = np.random.default_rng(3)
    g = np.arange(400); y = (rng.random(400) < 0.3).astype(int)
    good = np.where(y == 1, 0.9, 0.1)                       # bias 1
    over = np.where(y == 1, 0.9, np.where(rng.random(400) < 0.5, 0.9, 0.1))   # over-forecast
    d = bootstrap_difference(y, good, 0.5, over, 0.5, g, 100, 0.95, seed=0, continuous=False)
    assert d["bias"]["point"] < 0 and d["bias"]["p_a_better"] > 0.95


def test_non_probabilistic_scores_have_no_brier():
    y = np.array([0, 1] * 50); s = np.arange(100) * 1000.0
    out = bootstrap_scores(y, s, np.arange(100), 5e4, 20, 0.95, seed=0, probabilistic=False)
    assert np.isnan(out["brier"]["point"]) and np.isfinite(out["auc_roc"]["point"])


def test_duplicated_observations_are_collapsed(synthetic_project):
    raw = pd.read_csv(synthetic_project / "train_resc.csv")
    df = load_split(str(synthetic_project / "train_resc.csv"))
    n_unique = len(raw.drop_duplicates(["name", "timestamp"]))
    assert len(df) == n_unique and df.attrs["n_duplicate_rows_removed"] == len(raw) - n_unique > 0
    assert not df.duplicated(["name", "timestamp"]).any()
    multi = df["id_relatos"].dropna().str.contains("|", regex=False)
    assert multi.any()
    kept = load_split(str(synthetic_project / "train_resc.csv"), deduplicate_observations=False)
    assert len(kept) == len(raw)


def test_inconsistent_duplicates_raise(tmp_path):
    rows = [{"name": "a", "timestamp": "2022-01-01T00:00:00Z", "label": 1, "count": c, "id_relato": r,
             "glm_mean": 1.0, "glm_max": 1.0, "glm_sum": 1.0} for c, r in ((10, 1), (11, 2))]
    pd.DataFrame(rows).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="differ"):
        load_split(str(tmp_path / "d.csv"))


def test_report_detection_with_multiple_reports_per_observation():
    p = pd.DataFrame({"name": ["a", "b"], "label": [1, 1], "score": [0.9, 0.1], "id_relatos": ["1|2", "2|3"]})
    rep = report_detection(p, 0.5).set_index("id_relato")["detected"]
    assert rep.to_dict() == {"1": True, "2": True, "3": False}


def test_abi_fill_values_become_missing(tmp_path):
    rows = [{"name": n, "timestamp": "2022-01-01T00:00:00Z", "label": 0, "count": 10,
             "irw_min": 210.0, "irw_mean": 220.0, "irw_std": 3.0,
             "cphase_min": cmin, "cphase_mean": 222.0, "cphase_max": cmax, "cphase_std": 3.0,
             "llwv_min": 215.0, "llwv_mean": 225.0, "llwv_max": 230.0, "llwv_std": 2.0,
             "glm_mean": 0.0, "glm_max": 0.0, "glm_sum": 0.0}
            for n, cmin, cmax in (("a", 210.0, 232.0), ("b", 210.0, 65535.0), ("c", 134.9, 232.0))]
    pd.DataFrame(rows).to_csv(tmp_path / "f.csv", index=False)
    df = load_split(str(tmp_path / "f.csv")).set_index("name")
    assert df.attrs["n_rows_abi_invalidated"] == 2
    assert df.loc["a", ["cphase_min", "cphase_std"]].notna().all()
    assert df.loc[["b", "c"], ["cphase_min", "cphase_mean", "cphase_max", "cphase_std"]].isna().all().all()
    assert df[["irw_min", "llwv_max"]].notna().all().all()
    raw = load_split(str(tmp_path / "f.csv"), abi_invalid_to_nan=False)
    assert raw["cphase_max"].max() == 65535.0


def test_non_numeric_report_ids_are_kept_as_text():
    from hailid.data import _report_id_text
    assert _report_id_text(6825.0) == "6825" and _report_id_text("r-1") == "r-1" and _report_id_text(12.5) == "12.5"

"""Report-timing analysis: time window between storm observation and hail report (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from hailid.cli import main
from hailid.config import load_config
from hailid.data import load_split
from hailid.experiments import load_dataset, prepare_run, training_adjustments
from hailid.protocol import partitions

EXP_GRID = [
    {"id": "resc__H_resc", "dataset": "rescued", "hparams": "H_resc"},
    {"id": "resc__H_resc__pos10", "dataset": "rescued", "hparams": "H_resc", "max_report_offset_min": 10},
    {"id": "resc__H_resc__pos10__spw", "dataset": "rescued", "hparams": "H_resc", "max_report_offset_min": 10, "rescale_pos_weight": True},
    {"id": "resc__H_resc__pos10__negsub", "dataset": "rescued", "hparams": "H_resc", "max_report_offset_min": 10,
     "negative_subsample": "match_ratio"},
]


def _exp_cfg(project: Path) -> Path:
    cfg = yaml.safe_load((project / "cfg.yaml").read_text())
    cfg["experiments"]["grid"] = EXP_GRID
    cfg["experiments"]["comparisons"] = [{"a": r["id"], "b": "resc__H_resc"} for r in EXP_GRID[1:]]
    cfg["experiments"]["explain"]["jobs"] = []
    cfg["evaluation"]["positive_offset_scopes"] = [10]
    cfg["evaluation"]["report_offset_bins"] = [0, 10, 20, 30]
    p = project / "cfg_report_timing.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _rows(tmp_path: Path, rows: list[dict]) -> str:
    base = {"event": "CONTINUITY", "touching_left": False, "touching_right": False, "touching_up": False, "touching_down": False,
            "count": 100, "irw_min": 210.0, "irw_mean": 220.0, "irw_std": 3.0, "cphase_min": 211.0, "cphase_mean": 221.0,
            "cphase_max": 233.0, "cphase_std": 3.0, "llwv_min": 212.0, "llwv_mean": 222.0, "llwv_max": 232.0, "llwv_std": 3.0,
            "nae": 0.0, "glm_max": 1.0, "glm_mean": 1.0, "glm_sum": 1.0, "lat_ct": -20.0}
    p = tmp_path / "split.csv"
    pd.DataFrame([{**base, **r} for r in rows]).to_csv(p, index=False)
    return str(p)


def test_offset_is_minimum_over_matched_reports(tmp_path):
    t = "2021-03-01 18:30:00+00:00"
    path = _rows(tmp_path, [
        {"name": "a", "timestamp": t, "label": 1, "id_relato": 1.0, "horario_relato": "2021-03-01 18:05:00+00:00"},   # 25 min
        {"name": "a", "timestamp": t, "label": 1, "id_relato": 2.0, "horario_relato": "2021-03-01 18:35:00+00:00"},   # 5 min
        {"name": "b", "timestamp": t, "label": 0, "id_relato": np.nan, "horario_relato": np.nan},
    ])
    df = load_split(path)
    assert len(df) == 2
    assert df.set_index("name").loc["a", "report_offset_min"] == pytest.approx(5.0)
    assert df.set_index("name").loc["a", "id_relatos"] == "1|2"
    assert np.isnan(df.set_index("name").loc["b", "report_offset_min"])


def test_missing_report_time_column_gives_nan_and_window_refuses(tmp_path):
    path = _rows(tmp_path, [{"name": "a", "timestamp": "2021-03-01T18:30:00Z", "label": 1, "id_relato": 1.0},
                            {"name": "b", "timestamp": "2021-03-01T18:30:00Z", "label": 0, "id_relato": np.nan}])
    df = load_split(path)
    assert df["report_offset_min"].isna().all()
    with pytest.raises(ValueError, match="horario_relato"):
        prepare_run(df, {"features": ["count"]}, {"id": "x", "max_report_offset_min": 10})


def test_window_restricts_training_positives_only(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    assert set(df.loc[df["label"] == 1, "report_offset_min"].unique()) <= {0.0, 10.0, 20.0, 30.0}
    _, mask = prepare_run(df, cfg, EXP_GRID[1])
    ref, _ = partitions(df, cfg["protocol"])
    var, _ = partitions(df, cfg["protocol"], mask)
    for k in ("val", "test"):                                     # selection and evaluation data unchanged
        pd.testing.assert_frame_equal(ref[k], var[k])
    for k in ("fit", "final"):
        pos = var[k][var[k]["label"] == 1]
        assert (pos["report_offset_min"] <= 10).all() and len(pos) < (ref[k]["label"] == 1).sum()
        assert (var[k]["label"] == 0).sum() == (ref[k]["label"] == 0).sum()   # negatives untouched


def test_rescaled_weight_restores_weighted_balance(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    run = EXP_GRID[2]
    _, mask = prepare_run(df, cfg, run)
    p0 = cfg["hyperparameters"]["H_resc"]
    params, mask2, info = training_adjustments(df, cfg, run, p0, mask, seed=0)
    assert mask2 is mask
    assert params["scale_pos_weight"] == pytest.approx(p0["scale_pos_weight"] * info["train_pos_all"] / info["train_pos_kept"])
    assert p0["scale_pos_weight"] == cfg["hyperparameters"]["H_resc"]["scale_pos_weight"]      # config not modified
    w_ref = p0["scale_pos_weight"] * info["train_pos_all"] / info["train_neg_kept"]
    w_new = params["scale_pos_weight"] * info["train_pos_kept"] / info["train_neg_kept"]
    assert w_new == pytest.approx(w_ref)


def test_negative_subsample_restores_ratio_by_whole_families(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    run = EXP_GRID[3]
    _, mask = prepare_run(df, cfg, run)
    p0 = cfg["hyperparameters"]["H_resc"]
    params, m0, info = training_adjustments(df, cfg, run, p0, mask, seed=0)
    _, m0b, _ = training_adjustments(df, cfg, run, p0, mask, seed=0)
    _, m1, _ = training_adjustments(df, cfg, run, p0, mask, seed=1)
    assert params["scale_pos_weight"] == p0["scale_pos_weight"]
    assert m0.equals(m0b) and not m0.equals(m1)                  # deterministic per seed, varies across seeds
    tr = df["year"].isin(cfg["protocol"]["final_train_years"])
    neg_all = int((tr & (df["label"] == 0)).sum())
    ratio_ref = neg_all / info["train_pos_all"]
    ratio_new = info["train_neg_kept"] / info["train_pos_kept"]
    assert info["train_neg_kept"] >= info["train_neg_target"]
    assert abs(ratio_new - ratio_ref) / ratio_ref < 0.05
    dropped = df[~m0 & (df["label"] == 0)]
    assert set(dropped["year"]) <= set(cfg["protocol"]["final_train_years"])
    kept_names = set(df[m0 & (df["label"] == 0)]["name"])
    assert not (set(dropped["name"]) & kept_names)               # whole families only
    ref, _ = partitions(df, cfg["protocol"])
    var, _ = partitions(df, cfg["protocol"], m0)
    pd.testing.assert_frame_equal(ref["val"], var["val"])
    pd.testing.assert_frame_equal(ref["test"], var["test"])


def test_both_balance_options_refused(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    run = {**EXP_GRID[1], "rescale_pos_weight": True, "negative_subsample": "match_ratio"}
    with pytest.raises(ValueError, match="not both"):
        training_adjustments(df, cfg, run, cfg["hyperparameters"]["H_resc"], None, 0)


def test_report_timing_workflow(synthetic_project):
    cfgp = str(_exp_cfg(synthetic_project))
    main(["run", "--config", cfgp])
    main(["evaluate", "--config", cfgp])
    main(["compare", "--config", cfgp])
    out = synthetic_project / "results"
    grid = pd.read_csv(out / "grid_per_seed.csv")
    assert set(grid["run"]) == {r["id"] for r in EXP_GRID}
    assert grid["n_test"].nunique() == 1 and grid["n_val"].nunique() == 1
    ref = grid[grid["run"] == "resc__H_resc"]
    spw = grid[grid["run"] == "resc__H_resc__pos10__spw"]
    assert (spw["scale_pos_weight_used"].to_numpy() > ref["scale_pos_weight_used"].to_numpy()).all()
    assert (grid.loc[grid["run"] != "resc__H_resc", "train_pos_kept"] < ref["train_pos_all"].iloc[0]).all()
    ev = pd.read_csv(out / "evaluation_long.csv")
    assert "subset positives_within_10min" in set(ev["scope"])
    pod = ev[ev["level"] == "observation_level_positives_only"]
    assert set(pod["run"]) == {r["id"] for r in EXP_GRID} and pod["point"].between(0, 1).all()
    within = ev[(ev["scope"] == "subset positives_within_10min") & (ev["level"] == "observation_level") & (ev["metric"] == "csi")]
    assert len(within) == len(EXP_GRID)
    comp = pd.read_csv(out / "comparisons_paired.csv")
    assert set(comp["scope"]) == {"all", "positives_within_10min"}
    pred = pd.read_csv(out / "runs" / "resc__H_resc__pos10" / "seed00" / "test_predictions.csv.gz")
    assert pred.loc[pred["label"] == 1, "report_offset_min"].max() == 30.0        # test positives not filtered


def test_reference_run_is_untouched_by_adjustments(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    feats, mask = prepare_run(df, cfg, EXP_GRID[0])
    assert mask is None
    p0 = cfg["hyperparameters"]["H_resc"]
    params, mask2, info = training_adjustments(df, cfg, EXP_GRID[0], p0, mask, seed=3)
    assert params == p0 and mask2 is None and info["train_pos_kept"] == info["train_pos_all"]


def test_pod_by_offset_hand_computed():
    from hailid.experiments import pod_by_offset
    pred = pd.DataFrame({
        "name": ["a", "a", "b", "c", "c", "d", "e"],
        "label": [1, 1, 1, 1, 1, 1, 0],
        "report_offset_min": [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, np.nan],
        "score": [0.9, 0.1, 0.8, 0.2, 0.7, 0.9, 0.95],
    })
    out = pod_by_offset(pred, 0.5, [0, 10, 20, 30], n_boot=200, ci=0.95, seed=1)
    assert list(out) == ["0-10", "10-20", "20-30"]
    assert out["0-10"]["n_obs"] == 3 and out["0-10"]["n_families"] == 2 and out["0-10"]["point"] == pytest.approx(2 / 3)
    assert out["10-20"]["n_obs"] == 2 and out["10-20"]["point"] == pytest.approx(0.5)
    assert out["20-30"]["n_obs"] == 1 and out["20-30"]["point"] == pytest.approx(1.0)
    assert 0 <= out["0-10"]["low"] <= out["0-10"]["high"] <= 1
    with pytest.raises(ValueError, match="outside the bins"):
        pod_by_offset(pred, 0.5, [0, 10, 20], n_boot=10, ci=0.95, seed=1)


def test_negative_subsample_with_source_restriction_refused(synthetic_project):
    cfg = load_config(_exp_cfg(synthetic_project))
    df = load_dataset(cfg, "rescued")
    run = {**EXP_GRID[3], "negatives": ["hard"]}
    with pytest.raises(ValueError, match="negatives: restriction"):
        training_adjustments(df, cfg, run, cfg["hyperparameters"]["H_resc"], None, 0)


def test_explain_refuses_reweighted_runs(synthetic_project):
    cfgp = _exp_cfg(synthetic_project)
    cfg = yaml.safe_load(cfgp.read_text())
    cfg["experiments"]["explain"]["jobs"] = [{"run": "resc__H_resc__pos10__spw", "ale_1d": ["glm_sum"], "ale_2d": []}]
    cfgp.write_text(yaml.safe_dump(cfg))
    main(["run", "--config", str(cfgp), "--only", "resc__H_resc__pos10__spw", "--seeds", "0", "--hide-test"])
    with pytest.raises(NotImplementedError, match="rescale_pos_weight"):
        main(["explain", "--config", str(cfgp), "--seeds", "0"])

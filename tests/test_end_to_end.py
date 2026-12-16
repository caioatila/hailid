"""Smoke test of the full command-line workflow on synthetic data."""

import json

import pandas as pd
import pytest

from hailid.cli import main


def test_all_commands(synthetic_project):
    cfg = str(synthetic_project / "cfg.yaml")
    main(["all", "--config", cfg])
    out = synthetic_project / "results"
    grid = pd.read_csv(out / "grid_per_seed.csv")
    assert set(grid["run"]) >= {"nan__H_nan", "resc__H_resc", "resc__H_resc__hard_only", "resc__H_resc__sum_to_density"}
    assert grid.groupby("run")["n_test"].nunique().eq(1).all() and grid["n_test"].nunique() == 1   # same test set for every run
    assert (out / "grid_summary_across_seeds.csv").exists()
    assert (out / "config_resolved.json").exists()
    ev = pd.read_csv(out / "evaluation_long.csv")
    assert {"observation_level", "family_level", "family_level_window_matched", "report_level"} <= set(ev["level"])
    assert ev["scope"].str.startswith("band").any()
    assert "baseline__logistic_regression" in set(ev["run"])
    and_rule = ev[(ev["run"] == "baseline__rule_glm_sum_and_cphase_min") & (ev["metric"] == "auc_roc")]
    assert and_rule["point"].isna().all()                       # no AUC for a yes/no rule
    rule_brier = ev[(ev["run"] == "baseline__rule_area_km2") & ev["metric"].str.startswith("brier")]
    assert rule_brier["point"].isna().all()                     # no Brier for a raw-feature rule
    assert "observation_level_norefit_isotonic_2023" in set(ev["level"])
    comp = pd.read_csv(out / "comparisons_paired.csv")
    assert "resc__H_resc" in set(comp["a"]) and "baseline__logistic_regression" in set(comp["b"])
    assert comp["p_a_better"].between(0, 1).all()
    run_json = json.loads((out / "runs" / "resc__H_resc" / "seed00" / "run.json").read_text())
    assert run_json["provenance"]["input_sha256"]
    assert (out / "describe" / "cphase_split.csv").exists()


def test_evaluate_refuses_runs_with_changed_training_but_not_evaluation_settings(synthetic_project):
    cfgp = synthetic_project / "cfg.yaml"
    main(["run", "--config", str(cfgp), "--only", "resc__H_resc", "--seeds", "0"])
    cfgp.write_text(cfgp.read_text().replace("ci: 0.95", "ci: 0.9"))          # evaluation-only change: allowed
    main(["evaluate", "--config", str(cfgp), "--only", "resc__H_resc", "--seeds", "0"])
    cfgp.write_text(cfgp.read_text().replace("early_stopping_rounds: 5", "early_stopping_rounds: 6"))  # training change
    with pytest.raises(RuntimeError, match="different training configuration"):
        main(["evaluate", "--config", str(cfgp), "--only", "resc__H_resc", "--seeds", "0"])

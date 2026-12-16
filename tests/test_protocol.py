"""Leakage guarantees of the protocol and of the baselines."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from hailid import baselines as bl
from hailid.config import load_config
from hailid.experiments import load_dataset, prepare_run
from hailid.protocol import drop_shared_families, make_threshold_grid, partitions, run_protocol, select_threshold


@pytest.fixture()
def setup(synthetic_project):
    cfg = load_config(synthetic_project / "cfg.yaml")
    return cfg, load_dataset(cfg, "rescued")


def _run(cfg, df, seed=0, **kw):
    return run_protocol(df, cfg["features"], cfg["hyperparameters"]["H_resc"], cfg["xgb_common"], cfg["protocol"], seed, **kw)


def test_eval_set_never_contains_test_or_training_years(setup, monkeypatch):
    cfg, df = setup
    seen = []
    orig = xgb.XGBClassifier.fit

    def spy(self, X, y, *args, eval_set=None, **kw):
        seen.append({"train_index": X.index, "eval_index": [e[0].index for e in (eval_set or [])]})
        return orig(self, X, y, *args, eval_set=eval_set, **kw)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy)
    _run(cfg, df)
    years = df["year"]
    stage1, stage2 = seen
    assert set(years[stage1["train_index"]]) <= {2021, 2022}
    assert len(stage1["eval_index"]) == 1 and set(years[stage1["eval_index"][0]]) == {2023}
    assert set(years[stage2["train_index"]]) <= {2021, 2022, 2023}
    assert stage2["eval_index"] == []


def test_logistic_baseline_never_fits_on_test(setup, monkeypatch):
    cfg, df = setup
    seen = []
    orig = LogisticRegression.fit

    def spy(self, X, y, *a, **k):
        seen.append(len(X))
        return orig(self, X, y, *a, **k)

    monkeypatch.setattr(LogisticRegression, "fit", spy)
    parts, _ = partitions(df, cfg["protocol"])
    bl.logistic(df, cfg["features"], cfg["protocol"], [0.1, 1.0], seed=0)
    assert set(seen) <= {len(parts["fit"]), len(parts["final"])}


def test_rule_thresholds_ignore_test_labels(setup):
    cfg, df = setup
    parts, _ = partitions(df, cfg["protocol"])
    val, test = parts["val"], parts["test"]
    a = bl.single_rule(val, test, "glm_sum", 1)
    b = bl.single_rule(val, test.assign(label=1 - test["label"]), "glm_sum", 1)
    assert a["threshold"] == b["threshold"]
    assert np.isfinite(a["score"]).all()


def test_threshold_is_selected_on_validation_predictions(setup):
    cfg, df = setup
    res = _run(cfg, df)
    grid = make_threshold_grid(cfg["protocol"]["threshold_grid"])
    thr, _ = select_threshold(res.val_predictions["label"].to_numpy(), res.val_predictions["score"].to_numpy(), grid)
    assert thr == res.threshold
    assert set(res.val_predictions["year"]) == {2023} and set(res.test_predictions["year"]) == {2024}


def test_final_model_uses_early_stopped_rounds(setup):
    cfg, df = setup
    res = _run(cfg, df)
    assert res.model.get_booster().num_boosted_rounds() == res.best_iteration + 1


def test_deterministic_given_seed(setup):
    cfg, df = setup
    np.testing.assert_array_equal(_run(cfg, df, 3).test_predictions["score"], _run(cfg, df, 3).test_predictions["score"])


def test_shared_families_removed_from_training_side():
    train = pd.DataFrame({"name": ["a", "b", "c"], "x": [1, 2, 3]})
    kept, n = drop_shared_families(train, pd.DataFrame({"name": ["c", "d"]}))
    assert n == 1 and list(kept["name"]) == ["a", "b"]


def test_cross_year_family_rows_absent_from_training(setup, monkeypatch):
    cfg, df = setup
    fam = df.loc[df["year"] == 2023, "name"].iloc[0]
    extra = df[df["name"] == fam].head(1).copy()
    extra["timestamp"] = pd.Timestamp("2024-01-01T00:05:00Z")
    extra["year"] = 2024
    df2 = pd.concat([df, extra], ignore_index=True)
    seen = []
    orig = xgb.XGBClassifier.fit

    def spy(self, X, y, *args, eval_set=None, **kw):
        seen.append((X.index, [e[0].index for e in (eval_set or [])]))
        return orig(self, X, y, *args, eval_set=eval_set, **kw)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy)
    res = _run(cfg, df2)
    fam_rows = set(df2.index[df2["name"] == fam])
    (fit_idx, (val_idx,)), (final_idx, _) = seen
    assert not fam_rows & set(final_idx) and not fam_rows & set(val_idx) and not fam_rows & set(fit_idx)
    assert res.dropped_shared_families["val_vs_test"] >= 1
    assert fam in set(res.test_predictions["name"])


def test_train_mask_does_not_change_validation_or_test(setup):
    cfg, df = setup
    _, mask = prepare_run(df, cfg, {"negatives": ["hard"]})
    a, b = _run(cfg, df), _run(cfg, df, train_mask=mask)
    pd.testing.assert_frame_equal(a.test_predictions[["name", "timestamp", "label"]], b.test_predictions[["name", "timestamp", "label"]])
    assert len(a.val_predictions) == len(b.val_predictions)
    assert b.n_rows["final"] < a.n_rows["final"]

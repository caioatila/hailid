import numpy as np
import pytest

from hailid.metrics import categorical_scores, contingency, continuous_scores, scores_from_counts, threshold_curve


def test_scores_known_table():
    # a=20 hits, b=30 false alarms, c=10 misses, d=940 correct negatives
    s = scores_from_counts(20, 30, 10, 940)
    assert s["pod"] == pytest.approx(20 / 30)
    assert s["far"] == pytest.approx(30 / 50)
    assert s["csi"] == pytest.approx(20 / 60)
    assert s["bias"] == pytest.approx(50 / 30)
    assert s["f1"] == pytest.approx(40 / 80)
    expected_hss = 2 * (20 * 940 - 30 * 10) / ((20 + 10) * (10 + 940) + (20 + 30) * (30 + 940))
    assert s["hss"] == pytest.approx(expected_hss)


def test_f1_csi_identity():
    s = scores_from_counts(37, 51, 22, 900)
    assert s["f1"] == pytest.approx(2 * s["csi"] / (1 + s["csi"]))


def test_zero_denominator_is_nan():
    s = scores_from_counts(0, 0, 0, 10)
    assert np.isnan(s["pod"]) and np.isnan(s["csi"])


def test_contingency_weights():
    y = np.array([1, 1, 0, 0]); p = np.array([1, 0, 1, 0])
    assert contingency(y, p) == (1, 1, 1, 1)
    assert contingency(y, p, [2, 0, 3, 1]) == (2, 3, 0, 1)


def test_threshold_curve_matches_pointwise():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500); p = rng.random(500)
    grid = np.linspace(0, 1, 11)
    curve = threshold_curve(y, p, grid)
    for i, t in enumerate(grid):
        assert curve["csi"][i] == pytest.approx(categorical_scores(y, p, t)["csi"], nan_ok=True)


def test_continuous_weighted_equals_duplicated_rows():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200); p = rng.random(200); w = rng.integers(0, 3, 200)
    a = continuous_scores(y, p, w)
    b = continuous_scores(np.repeat(y, w), np.repeat(p, w))
    assert a["auc_roc"] == pytest.approx(b["auc_roc"])
    assert a["brier"] == pytest.approx(b["brier"])

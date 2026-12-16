"""Synthetic data shaped like the real CSVs (no real data is used in tests)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

FEATURES = ["count", "irw_min", "irw_mean", "irw_std", "cphase_min", "cphase_mean", "cphase_max", "cphase_std",
            "llwv_min", "llwv_mean", "llwv_max", "llwv_std", "nae", "glm_mean", "glm_max", "glm_sum", "lat_ct"]


def make_frame(seed: int = 0, families_per_year: int = 120, years=(2021, 2022, 2023, 2024)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    rid = 0
    for year in years:
        for f in range(families_per_year):
            label = int(rng.random() < 0.2)
            source = "pos" if label else ("soft" if rng.random() < 0.1 else "hard")
            name = f"fam-{year}-{f}"
            t0 = pd.Timestamp(f"{year}-03-01T18:00:00Z") + pd.Timedelta(days=int(rng.integers(0, 250)))
            lat = rng.uniform(-30, -5)
            rid += label
            for k in range(int(rng.integers(1, 5))):
                cold = 215 - 2 * label + rng.normal(0, 6)
                flashes = rng.poisson(rng.choice([0, 30]) + 25 * label)
                rows.append({
                    "Unnamed: 0": len(rows), "id_relato": float(rid) if label else np.nan,
                    "horario_relato": t0 if label else np.nan, "multiplos_matches": np.nan,
                    "name": name, "timestamp": (t0 + pd.Timedelta(minutes=10 * k)).isoformat(),
                    "event": "CONTINUITY" if k else "SPONTANEOUS_GENERATION",
                    "touching_left": False, "touching_right": False, "touching_up": False, "touching_down": False,
                    "count": int(rng.integers(100, 3000) * (1 + 0.3 * label)),
                    "irw_min": cold, "irw_mean": cold + 10, "irw_std": rng.uniform(1, 8),
                    "cphase_min": cold + 1, "cphase_mean": cold + 11, "cphase_max": 233, "cphase_std": rng.uniform(1, 8),
                    "llwv_min": cold + 2, "llwv_mean": cold + 12, "llwv_max": 232, "llwv_std": rng.uniform(1, 8),
                    "nae": rng.normal(0, 1), "glm_max": float(flashes) / 4 if flashes else np.nan,
                    "glm_mean": float(flashes) / 10 if flashes else np.nan, "glm_sum": float(flashes) if flashes else np.nan,
                    "relationships": np.nan, "geometry": "POLYGON EMPTY", "lat_ct": lat, "label": label,
                    "_source": source,
                })
    df = pd.DataFrame(rows)
    # As in the real files: a polygon matched to two reports appears twice (different id_relato).
    extra = df[df["label"] == 1].iloc[::5].copy()
    extra["id_relato"] = extra["id_relato"] + 10000
    return pd.concat([df, extra], ignore_index=True)


@pytest.fixture()
def synthetic_project(tmp_path: Path) -> Path:
    df = make_frame()
    rescued = df.copy()
    nan = df.copy()
    nan.loc[nan.sample(frac=0.01, random_state=1).index, ["cphase_min", "cphase_mean", "cphase_max", "cphase_std"]] = np.nan
    year = pd.to_datetime(df["timestamp"], utc=True).dt.year
    for tag, d in (("nan", nan), ("resc", rescued)):
        d[year < 2024].drop(columns="_source").to_csv(tmp_path / f"train_{tag}.csv", index=False)
        d[year == 2024].drop(columns="_source").to_csv(tmp_path / f"test_{tag}.csv", index=False)
    neg = df[df["label"] == 0][["name", "timestamp", "_source"]].rename(columns={"_source": "neg_source"})
    neg.to_csv(tmp_path / "negative_sources.csv", index=False)

    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "revision.yaml").read_text())
    cfg["data"]["train_csv"] = {"with_nan": "train_nan.csv", "rescued": "train_resc.csv"}
    cfg["data"]["test_csv"] = {"with_nan": "test_nan.csv", "rescued": "test_resc.csv"}
    cfg["data"]["negative_sources_csv"] = "negative_sources.csv"
    cfg["output_dir"] = "results"
    cfg["seeds"] = [0, 1]
    for hp in cfg["hyperparameters"].values():
        hp["n_estimators"] = 40
    cfg["xgb_common"]["n_jobs"] = 1
    cfg["protocol"]["early_stopping_rounds"] = 5
    cfg["bootstrap"].update({"n_boot": 50})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path

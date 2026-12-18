"""Experiment runner.

- ``run_grid``   : model runs (EXP-01/02 dataset x hyperparameters; EXP-05 negative design; EXP-08 lightning density)
- ``run_baselines`` : EXP-10 reference methods, saved in the same format as model runs
- ``evaluate_run``  : EXP-03/04/11a observation-, family- and report-level scores with cluster-bootstrap CIs
- ``compare``       : paired family-bootstrap differences between runs
- ``describe``      : EXP-07/08 descriptive tables (no model)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import baselines as bl
from .config import config_hash
from .bootstrap import bootstrap_difference, bootstrap_proportion, bootstrap_scores
from .data import add_glm_density, attach_negative_sources, check_versions_identical_rows, load_split, read_csv_name_as_text
from .events import apply_subset, family_band, family_table, report_detection, window_matched_family_table
from .metrics import categorical_scores, continuous_scores, reliability_table
from .protocol import make_threshold_grid, partitions, run_protocol, threshold_for_recall
from .provenance import record, sha256_file

CODE_DIR = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- io helpers
def _clean(o: Any) -> Any:
    """Make an object strict-JSON serialisable (NaN/inf -> None, NumPy scalars -> Python)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o if isinstance(o, (str, int, float, bool)) or o is None else str(o)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, allow_nan=False), encoding="utf-8")


def _read_pred(path: Path) -> pd.DataFrame:
    df = read_csv_name_as_text(str(path))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    return df


def _run_dir(cfg: dict[str, Any], run_id: str, seed: int) -> Path:
    return Path(cfg["output_dir"]) / "runs" / run_id / f"seed{seed:02d}"


def save_resolved_config(cfg: dict[str, Any]) -> None:
    """Write the resolved configuration and its hash next to the results."""
    _write_json(Path(cfg["output_dir"]) / "config_resolved.json", {"config_hash": config_hash(cfg), "config": cfg})


# ----------------------------------------------------------------------------- training hash
def _data_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    d = cfg["data"]
    return {k: d.get(k) for k in ("glm_nan_means_zero", "glm_outage_min_polygons", "glm_outage_keep_nan", "deduplicate_observations",
                                  "abi_invalid_to_nan")}


def _input_hashes(cfg: dict[str, Any], dataset: str) -> dict[str, str]:
    d = cfg["data"]
    files = [d["train_csv"][dataset], d["test_csv"][dataset]] + ([d["negative_sources_csv"]] if d.get("negative_sources_csv") else [])
    return {Path(f).name: sha256_file(f) for f in files}


def training_hash(cfg: dict[str, Any], run_id: str) -> str:
    """Hash of everything a saved run's predictions depend on, and nothing else.

    Evaluation-only settings (bootstrap, bands, subsets, comparisons) are excluded,
    so changing them does not invalidate trained runs; input checksums are included,
    so changed data does.
    """
    common = {"features": cfg["features"], "protocol": cfg["protocol"], "data_settings": _data_settings(cfg)}
    if run_id.startswith("baseline__"):
        spec = cfg["experiments"]["baselines"]
        payload = {**common, "kind": "baseline", "spec": spec, "inputs": _input_hashes(cfg, spec["dataset"])}
    else:
        run = next((r for r in cfg["experiments"]["grid"] if r["id"] == run_id), None)
        if run is None:
            raise KeyError(f"run {run_id} is not in the configuration")
        payload = {**common, "kind": "model", "run": run, "xgb_common": cfg["xgb_common"],
                   "hyperparameters": cfg["hyperparameters"][run["hparams"]], "inputs": _input_hashes(cfg, run["dataset"])}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- data
def load_dataset(cfg: dict[str, Any], which: str) -> pd.DataFrame:
    """Concatenate the 2021-2023 and 2024 files of one dataset version and attach negative sources."""
    d = cfg["data"]
    kw = {"glm_nan_means_zero": d.get("glm_nan_means_zero", True), "glm_outage_min_polygons": d.get("glm_outage_min_polygons", 20),
          "glm_outage_keep_nan": d.get("glm_outage_keep_nan", False),
          "deduplicate_observations": d.get("deduplicate_observations", True),
          "abi_invalid_to_nan": d.get("abi_invalid_to_nan", True)}
    parts = [load_split(d["train_csv"][which], **kw), load_split(d["test_csv"][which], **kw)]
    n_dup = sum(p.attrs.get("n_duplicate_rows_removed", 0) for p in parts)
    n_inv = sum(p.attrs.get("n_rows_abi_invalidated", 0) for p in parts)
    df = pd.concat(parts, ignore_index=True)
    dup = df.duplicated(["name", "timestamp"])
    if kw["deduplicate_observations"] and dup.any():
        raise ValueError(f"{int(dup.sum())} observations repeated across the train/test files")
    df = add_glm_density(attach_negative_sources(df, d.get("negative_sources_csv")))
    df.attrs["n_duplicate_rows_removed"] = n_dup
    df.attrs["n_rows_abi_invalidated"] = n_inv
    return df


def prepare_run(df: pd.DataFrame, cfg: dict[str, Any], run: dict[str, Any]) -> tuple[list[str], pd.Series | None]:
    """Features of a run and its training-partition mask.

    The mask restricts the *training* partitions only (see :func:`protocol.partitions`):
    ``negatives`` keeps negatives of the listed sources; ``max_report_offset_min``
    (report-timing analysis) keeps hail-producing observations whose nearest report lies within
    that many minutes. Validation and test rows are never filtered.
    """
    feats = [f for f in cfg["features"] if f not in run.get("drop_features", [])] + list(run.get("add_features", []))
    keep_neg = run.get("negatives")
    mask = None if not keep_neg else (df["label"] == 1) | df["neg_source"].isin(keep_neg)
    mx = run.get("max_report_offset_min")
    if mx is not None:
        pos = df["label"] == 1
        if df.loc[pos, "report_offset_min"].isna().any():
            raise ValueError("max_report_offset_min needs horario_relato for every hail-producing row of the source files")
        ok = ~pos | (df["report_offset_min"] <= float(mx))
        mask = ok if mask is None else (mask & ok)
    return feats, mask


def training_adjustments(df: pd.DataFrame, cfg: dict[str, Any], run: dict[str, Any], params: dict[str, Any],
                         mask: pd.Series | None, seed: int) -> tuple[dict[str, Any], pd.Series | None, dict[str, Any]]:
    """Report-timing analysis: keep the class balance of the training data when positives are removed.

    Counts are taken over ``final_train_years`` (2021-2023), with and without the
    mask. Two run options (use at most one):

    - ``rescale_pos_weight: true``: multiply ``scale_pos_weight`` by
      (positives without mask) / (positives with mask), so the weighted
      positive:negative balance equals that of the reference run;
    - ``negative_subsample: match_ratio``: drop whole negative storm families at
      random (seeded by ``seed``) from the training years until the
      negative:positive ratio of the reference run is restored.

    Returns the parameters, the (possibly further restricted) mask and a dict of
    diagnostics recorded in the run summary.
    """
    rescale = bool(run.get("rescale_pos_weight", False))
    sub = run.get("negative_subsample")
    if rescale and sub:
        raise ValueError(f"run {run['id']}: use rescale_pos_weight or negative_subsample, not both")
    if sub not in (None, "match_ratio"):
        raise ValueError(f"run {run['id']}: unknown negative_subsample {sub!r}")
    if sub and run.get("negatives"):
        raise ValueError(f"run {run['id']}: negative_subsample cannot be combined with a negatives: restriction")
    years = cfg["protocol"]["final_train_years"]
    tr = df["year"].isin(years)
    m = pd.Series(True, index=df.index) if mask is None else mask.reindex(df.index, fill_value=False)
    pos_all = int((tr & (df["label"] == 1)).sum())
    neg_all = int((tr & (df["label"] == 0)).sum())
    pos_kept = int((tr & m & (df["label"] == 1)).sum())
    if pos_kept == 0:
        raise ValueError(f"run {run['id']}: no hail-producing training observations left")
    info: dict[str, Any] = {"train_pos_all": pos_all, "train_pos_kept": pos_kept}
    params = dict(params)
    if rescale:
        params["scale_pos_weight"] = float(params["scale_pos_weight"]) * pos_all / pos_kept
    if sub == "match_ratio":
        neg = tr & m & (df["label"] == 0)
        target = int(round(neg_all * pos_kept / pos_all))
        sizes = df.loc[neg, "name"].value_counts().sort_index()
        rng = np.random.default_rng([int(seed), 20261216])
        order = sizes.index.to_numpy()[rng.permutation(len(sizes))]
        cum = sizes.loc[order].cumsum().to_numpy()
        k = int(np.searchsorted(cum, target, side="left")) + 1     # smallest number of families reaching the target
        keep_fams = set(order[:min(k, len(order))])
        drop = neg & ~df["name"].isin(keep_fams)
        m = m & ~drop
        mask = m
        info["train_neg_target"] = target
    info["train_neg_kept"] = int((tr & m & (df["label"] == 0)).sum())
    info["scale_pos_weight_used"] = float(params["scale_pos_weight"])
    return params, mask, info


# ----------------------------------------------------------------------------- model grid
def run_grid(cfg: dict[str, Any], only: list[str] | None = None, seeds: list[int] | None = None, hide_test: bool = False) -> pd.DataFrame:
    """Train every configured run for every seed; save predictions, curves, importances and per-seed scores."""
    grid = make_threshold_grid(cfg["protocol"]["threshold_grid"])
    partial = bool(only) or seeds is not None
    seeds = seeds if seeds is not None else list(cfg["seeds"])
    runs = [r for r in cfg["experiments"]["grid"] if not only or r["id"] in only]
    d = cfg["data"]
    if {"with_nan", "rescued"} <= set(d["train_csv"]):
        check_versions_identical_rows([d["train_csv"]["with_nan"], d["test_csv"]["with_nan"]],
                                      [d["train_csv"]["rescued"], d["test_csv"]["rescued"]])
    cache = {w: load_dataset(cfg, w) for w in {r["dataset"] for r in runs}}
    save_resolved_config(cfg)
    prov = record(cfg, CODE_DIR)
    rows = []
    for run in runs:
        df = cache[run["dataset"]]
        feats, mask0 = prepare_run(df, cfg, run)
        params0 = cfg["hyperparameters"][run["hparams"]]
        for seed in seeds:
            params, mask, adj = training_adjustments(df, cfg, run, params0, mask0, seed)
            res = run_protocol(df, feats, params, cfg["xgb_common"], cfg["protocol"], seed, train_mask=mask)
            rdir = _run_dir(cfg, run["id"], seed)
            rdir.mkdir(parents=True, exist_ok=True)
            res.val_predictions.to_csv(rdir / "val_predictions.csv.gz", index=False)
            res.test_predictions.to_csv(rdir / "test_predictions.csv.gz", index=False)
            pd.DataFrame(res.val_curve).to_csv(rdir / "val_threshold_curve.csv", index=False)
            pd.DataFrame(res.test_curve_diagnostic).to_csv(rdir / "test_threshold_curve_DIAGNOSTIC_ONLY.csv", index=False)
            res.model.save_model(rdir / "model.json")          # final model, read by the SHAP/ALE step (EXP-06)
            booster = res.model.get_booster()
            pd.DataFrame({"gain": pd.Series(booster.get_score(importance_type="gain")),
                          "total_gain": pd.Series(booster.get_score(importance_type="total_gain"))}).to_csv(rdir / "importance.csv")

            yv, pv = res.val_predictions["label"].to_numpy(), res.val_predictions["score"].to_numpy()
            yt, pt = res.test_predictions["label"].to_numpy(), res.test_predictions["score"].to_numpy()
            thr_rec = threshold_for_recall(yv, pv, grid, cfg["evaluation"]["recall_target_on_validation"])
            at_rec = categorical_scores(yt, pt, thr_rec)
            row = {"run": run["id"], "seed": seed, "threshold": res.threshold, "best_iteration": res.best_iteration,
                   "hit_round_cap": res.hit_round_cap, "base_rate_train": res.base_rate_train, "features": ",".join(feats),
                   **{f"n_{k}": v for k, v in res.n_rows.items()},
                   **{f"dropped_{k}": v for k, v in res.dropped_shared_families.items()},
                   **{f"VALIDATION_OPTIMISTIC_{k}": v for k, v in categorical_scores(yv, pv, res.threshold).items() if k in ("pod", "far", "csi")},
                   **{f"test_{k}": v for k, v in categorical_scores(yt, pt, res.threshold).items()},
                   **{(f"test_{k}_uncalibrated_score" if k in ("brier", "bss") else f"test_{k}"): v
                      for k, v in continuous_scores(yt, pt, base_rate=res.base_rate_train).items()},
                   "recall_target_threshold": thr_rec,
                   "recall_target_val_pod": categorical_scores(yv, pv, thr_rec)["pod"],
                   **{f"recall_target_test_{k}": at_rec[k] for k in ("pod", "precision", "csi", "far")},
                   "test_csi_at_0p5": categorical_scores(yt, pt, 0.5)["csi"],
                   "test_norefit_csi": categorical_scores(yt, res.test_predictions["score_norefit"], res.threshold)["csi"],
                   **adj}
            _write_json(rdir / "run.json", {"run": run, "seed": seed, "binary_score": False, "probabilistic": True,
                                            "training_hash": training_hash(cfg, run["id"]), "provenance": prov, "summary": row})
            rows.append(row)
            shown = (f"validation CSI={row['VALIDATION_OPTIMISTIC_csi']:.3f} (test hidden)" if hide_test
                     else f"test CSI={row['test_csi']:.3f} AUC={row['test_auc_roc']:.3f}")
            print(f"[grid] {run['id']} seed={seed} thr={res.threshold:.2f} it={res.best_iteration} {shown}", flush=True)
    table = pd.DataFrame(rows)
    if not table.empty:
        table.to_csv(Path(cfg["output_dir"]) / f"grid_per_seed{'_partial' if partial else ''}.csv", index=False)
    return table


def summarise_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation across seeds for every numeric column, per run."""
    num = table.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    g = num.groupby(table["run"])
    return g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).reset_index()


# ----------------------------------------------------------------------------- baselines
def run_baselines(cfg: dict[str, Any]) -> list[str]:
    """EXP-10: save each reference method as a run (``baseline__<name>``, seed 0) for :func:`evaluate_run`."""
    spec = cfg["experiments"]["baselines"]
    df = load_dataset(cfg, spec["dataset"])
    parts, _ = partitions(df, cfg["protocol"])
    val, test = parts["val"], parts["test"]
    results = [bl.single_rule(val, test, r["feature"], r["sign"]) for r in spec["single_rules"]]
    results += [bl.and_rule(val, test, r["f1"], r["s1"], r["f2"], r["s2"]) for r in spec["and_rules"]]
    results.append(bl.logistic(df, cfg["features"], cfg["protocol"], spec["logistic_c_grid"], seed=0))
    save_resolved_config(cfg)
    prov = record(cfg, CODE_DIR)
    keep = [c for c in ("name", "timestamp", "year", "label", "lat_ct", "id_relato", "id_relatos", "neg_source", "area_km2", "irw_min", "cphase_min",
                         "report_offset_min") if c in test.columns]
    base_rate = float(parts["final"]["label"].mean())
    ids = []
    for r in results:
        rid = f"baseline__{r['name']}"
        rdir = _run_dir(cfg, rid, 0)
        rdir.mkdir(parents=True, exist_ok=True)
        test[keep].assign(score=r["score"]).to_csv(rdir / "test_predictions.csv.gz", index=False)
        summary = {"run": rid, "seed": 0, "threshold": r["threshold"], "rule": r["rule"], "base_rate_train": base_rate}
        _write_json(rdir / "run.json", {"run": {"id": rid}, "seed": 0, "binary_score": r["binary"], "probabilistic": r["probabilistic"],
                                        "training_hash": training_hash(cfg, rid), "provenance": prov, "summary": summary})
        ids.append(rid)
        print(f"[baseline] {rid}: {r['rule']}", flush=True)
    return ids


# ----------------------------------------------------------------------------- evaluation
def _check_hash(cfg: dict[str, Any], meta: dict[str, Any], rdir: Path) -> None:
    run_id = meta["run"]["id"]
    if meta.get("training_hash") != training_hash(cfg, run_id):
        raise RuntimeError(f"{rdir}: produced with a different training configuration or input data; rerun it before evaluating")


def convective_day(pred: pd.DataFrame) -> pd.Series:
    """Cluster label per row: the 12-12 UTC convective day of the family's first observation.

    Afternoon-evening convection over Brazil spans 00 UTC, so calendar days would split
    storms; using the family's first observation keeps every family inside one day cluster.
    """
    first = pred.groupby("name")["timestamp"].min()
    day = (first - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    return pred["name"].map(day)


def evaluate_run(cfg: dict[str, Any], run_id: str, seed: int) -> dict[str, Any]:
    """Scores with cluster-bootstrap CIs for one saved run.

    Scopes: all test data; each latitude band (one band per family, from its
    median latitude); test negatives restricted to hard negatives (secondary);
    configured subsets (exploratory, EXP-11a). Levels: observation (family
    clusters, and UTC-day clusters as a sensitivity), family (all observations,
    and negative families cut to positive-like window lengths), report (POD only).
    """
    ev, bs = cfg["evaluation"], cfg["bootstrap"]
    rdir = _run_dir(cfg, run_id, seed)
    meta = json.loads((rdir / "run.json").read_text(encoding="utf-8"))
    _check_hash(cfg, meta, rdir)
    thr = float(meta["summary"]["threshold"])
    binary = bool(meta.get("binary_score", False))
    probabilistic = bool(meta.get("probabilistic", True))
    base_rate = meta["summary"].get("base_rate_train")
    pred = _read_pred(rdir / "test_predictions.csv.gz")
    kw = dict(threshold=thr, n_boot=bs["n_boot"], ci=bs["ci"], seed=bs["seed"], binary_score=binary, base_rate=base_rate,
              probabilistic=probabilistic)
    skipped: list[str] = []

    def block(p: pd.DataFrame) -> dict[str, Any]:
        fam = family_table(p)
        fam_w = window_matched_family_table(p, seed=bs["seed"])
        rep = report_detection(p, thr)
        day = convective_day(p)
        return {
            "n_obs": int(len(p)), "n_obs_pos": int(p["label"].sum()),
            "n_families": int(len(fam)), "n_families_pos": int(fam["label"].sum()),
            "obs_per_family": {str(k): v for k, v in fam.groupby("label")["n_obs"].describe().round(2).to_dict("index").items()},
            "observation_level": bootstrap_scores(p["label"], p["score"], p["name"], **kw),
            "observation_level_convective_day_clusters": bootstrap_scores(p["label"], p["score"], day, **kw),
            "family_level": bootstrap_scores(fam["label"], fam["score"], fam["name"], **kw),
            # single random draw of negative windows; its CI ignores window-placement randomness
            "family_level_window_matched": bootstrap_scores(fam_w["label"], fam_w["score"], fam_w["name"], **kw),
            "report_level_pod": {"n_reports": int(len(rep)),
                                 **bootstrap_proportion(rep["detected"].to_numpy(), bs["n_boot"], bs["ci"], bs["seed"])},
        }

    out: dict[str, Any] = {"run": run_id, "seed": seed, "threshold": thr, "binary_score": binary, "all": block(pred)}
    if not binary and "score_norefit" in pred.columns:
        out["no_refit_sensitivity"] = bootstrap_scores(pred["label"], pred["score_norefit"], pred["name"], **kw)
        out["reliability_norefit_isotonic_2023"] = reliability_table(pred["label"], pred["prob_norefit_calibrated"], ev["reliability_bins"])
        out["calibrated_norefit_brier"] = continuous_scores(pred["label"], pred["prob_norefit_calibrated"], base_rate=base_rate)

    pred = pred.assign(band=family_band(pred, ev["lat_band_edges"]))
    out["bands"] = {}
    for b, p in pred.groupby("band", sort=True):
        if p["label"].nunique() == 2:
            out["bands"][b] = block(p)
        else:
            skipped.append(f"band {b}")
    scopes = {"test_negatives_hard_only": pred[(pred["label"] == 1) | (pred["neg_source"] == "hard")]}
    scopes.update({f"EXPLORATORY_{k}": apply_subset(pred, rule) for k, rule in ev.get("subsets", {}).items()})
    if "report_offset_min" in pred.columns and pred.loc[pred["label"] == 1, "report_offset_min"].notna().all():
        for mx in map(float, ev.get("positive_offset_scopes", [])):
            # report-timing analysis: positives defined with a narrower time window; positives farther from their report are left out
            scopes[f"positives_within_{mx:g}min"] = pred[(pred["label"] == 0) | (pred["report_offset_min"] <= float(mx))]
        edges = [float(e) for e in ev.get("report_offset_bins", [])]
        if edges:
            out["pod_by_report_offset"] = pod_by_offset(pred, thr, edges, bs["n_boot"], bs["ci"], bs["seed"])
    out["subsets"] = {}
    for name, p in scopes.items():
        if p["label"].nunique() == 2:
            out["subsets"][name] = block(p)
        else:
            skipped.append(f"subset {name}")
    out["skipped_scopes_single_class"] = skipped
    if skipped:
        print(f"[evaluate] {run_id}: skipped (one class only): {skipped}", flush=True)
    _write_json(rdir / "evaluation.json", out)
    return out


def pod_by_offset(pred: pd.DataFrame, thr: float, edges: list[float], n_boot: int, ci: float, seed: int) -> dict[str, Any]:
    """Report-timing analysis: observation-level POD of test positives by minutes to their nearest report.

    Bins are ``[e0, e1], (e1, e2], ...``; labels read '0-10', '10-20', ... . The
    interval resamples whole storm families within each bin (a family can
    contribute observations to several bins). Raises if a positive falls outside
    the bins.
    """
    pos = pred[pred["label"] == 1]
    off = pos["report_offset_min"].to_numpy(dtype=float)
    if (off < edges[0]).any() or (off > edges[-1]).any():
        raise ValueError(f"report offsets outside the bins {edges}")
    det = (pos["score"].to_numpy() >= thr).astype(float)
    idx = np.digitize(off, edges[1:-1], right=True)            # 0 for [e0, e1], 1 for (e1, e2], ...
    names = pos["name"].to_numpy()
    out: dict[str, Any] = {}
    for i in range(len(edges) - 1):
        sel = idx == i
        label = f"{edges[i]:g}-{edges[i + 1]:g}"
        d, n = det[sel], names[sel]
        fams, inv = np.unique(n, return_inverse=True)
        hits = np.bincount(inv, weights=d, minlength=fams.size)
        cnt = np.bincount(inv, minlength=fams.size).astype(float)
        rng = np.random.default_rng(seed)
        reps = []
        for _ in range(n_boot if fams.size else 0):
            k = rng.integers(0, fams.size, fams.size)
            reps.append(hits[k].sum() / cnt[k].sum())
        lo, hi = (np.quantile(reps, [(1 - ci) / 2, 1 - (1 - ci) / 2]) if reps else (np.nan, np.nan))
        out[label] = {"n_obs": int(sel.sum()), "n_families": int(fams.size), "point": float(d.mean()) if d.size else np.nan,
                      "low": float(lo), "high": float(hi), "valid_replicates": len(reps)}
    return out


def flatten_evaluation(ev: dict[str, Any]) -> pd.DataFrame:
    """Long table: scope x level x metric with point estimate and CI."""
    rows = []
    scopes = [("all", ev["all"])] + [(f"band {k}", v) for k, v in ev["bands"].items()] + [(f"subset {k}", v) for k, v in ev["subsets"].items()]
    levels = ("observation_level", "observation_level_convective_day_clusters", "family_level", "family_level_window_matched")
    for scope, blk in scopes:
        base = {"run": ev["run"], "seed": ev["seed"], "scope": scope, "n_obs": blk["n_obs"], "n_obs_pos": blk["n_obs_pos"],
                "n_families": blk["n_families"], "n_families_pos": blk["n_families_pos"]}
        for level in levels:
            for metric, v in blk[level].items():
                name = f"{metric}_uncalibrated_score" if metric in ("brier", "bss") else metric
                rows.append({**base, "level": level, "metric": name, **v})
        rp = blk["report_level_pod"]
        rows.append({**base, "level": "report_level", "metric": "pod",
                     **{k: rp[k] for k in ("point", "low", "high", "valid_replicates")}, "n_reports": rp["n_reports"]})
    for k, v in ev.get("pod_by_report_offset", {}).items():
        rows.append({"run": ev["run"], "seed": ev["seed"], "scope": f"positives offset {k} min", "n_obs": v["n_obs"], "n_obs_pos": v["n_obs"],
                     "n_families_pos": v["n_families"], "level": "observation_level_positives_only", "metric": "pod",
                     **{kk: v[kk] for kk in ("point", "low", "high", "valid_replicates")}})
    if "calibrated_norefit_brier" in ev:
        allb = ev["all"]
        for metric in ("brier", "bss"):
            rows.append({"run": ev["run"], "seed": ev["seed"], "scope": "all", "n_obs": allb["n_obs"], "n_obs_pos": allb["n_obs_pos"],
                         "n_families": allb["n_families"], "n_families_pos": allb["n_families_pos"],
                         "level": "observation_level_norefit_isotonic_2023", "metric": metric,
                         "point": ev["calibrated_norefit_brier"][metric]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- paired comparisons
def compare(cfg: dict[str, Any], seed: int = 0) -> pd.DataFrame:
    """Paired family-bootstrap differences ``A - B`` for the configured pairs (same 2024 rows)."""
    bs = cfg["bootstrap"]
    rows = []
    for pair in cfg["experiments"].get("comparisons", []):
        da, db = _run_dir(cfg, pair["a"], seed), _run_dir(cfg, pair["b"], seed)
        if not (da / "run.json").exists() or not (db / "run.json").exists():
            print(f"[compare] skipped {pair}: missing run", flush=True)
            continue
        ma = json.loads((da / "run.json").read_text(encoding="utf-8"))
        mb = json.loads((db / "run.json").read_text(encoding="utf-8"))
        _check_hash(cfg, ma, da)
        _check_hash(cfg, mb, db)
        pa, pb = _read_pred(da / "test_predictions.csv.gz"), _read_pred(db / "test_predictions.csv.gz")
        cols_b = ["name", "timestamp", "label", "score"] + (["report_offset_min"] if "report_offset_min" in pb.columns else [])
        m = pa.merge(pb[cols_b], on=["name", "timestamp"], suffixes=("_a", "_b"), validate="one_to_one")
        if "report_offset_min_b" in m.columns:
            if not m["report_offset_min_a"].equals(m["report_offset_min_b"]):
                raise ValueError(f"{pair}: runs disagree on report_offset_min")
            m = m.rename(columns={"report_offset_min_a": "report_offset_min"}).drop(columns="report_offset_min_b")
        if len(m) != len(pa) or len(m) != len(pb) or not (m["label_a"] == m["label_b"]).all():
            raise ValueError(f"{pair}: runs were not evaluated on identical rows and labels")
        m = m.rename(columns={"label_a": "label"})
        cont = not (ma.get("binary_score") or mb.get("binary_score"))
        res = bootstrap_difference(m["label"], m["score_a"], ma["summary"]["threshold"], m["score_b"], mb["summary"]["threshold"],
                                   m["name"], bs["n_boot"], bs["ci"], bs["seed"], continuous=cont)
        rows.extend({"a": pair["a"], "b": pair["b"], "scope": "all", "metric": k, **v} for k, v in res.items())
        if "report_offset_min" in m.columns and m.loc[m["label"] == 1, "report_offset_min"].notna().all():
            for mx in map(float, cfg["evaluation"].get("positive_offset_scopes", [])):
                s = m[(m["label"] == 0) | (m["report_offset_min"] <= float(mx))]
                r2 = bootstrap_difference(s["label"], s["score_a"], ma["summary"]["threshold"], s["score_b"], mb["summary"]["threshold"],
                                          s["name"], bs["n_boot"], bs["ci"], bs["seed"], continuous=cont)
                rows.extend({"a": pair["a"], "b": pair["b"], "scope": f"positives_within_{mx:g}min", "metric": k, **v} for k, v in r2.items())
    table = pd.DataFrame(rows)
    table.to_csv(Path(cfg["output_dir"]) / "comparisons_paired.csv", index=False)
    return table


# ----------------------------------------------------------------------------- descriptive diagnostics
def describe(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """EXP-07 / EXP-08 descriptive tables (no model involved)."""
    spec = cfg["experiments"]["describe"]
    df = load_dataset(cfg, spec["dataset"])
    edges = cfg["evaluation"]["lat_band_edges"]
    df = df.assign(band=family_band(df, edges),
                   group=np.where(df["label"] == 1, "positive", "negative_" + df["neg_source"].astype(str)))
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    cols = ["cphase_min", "irw_min", "irw_mean", "llwv_max", "area_km2", "glm_sum", "glm_density"]
    tables: dict[str, pd.DataFrame] = {}
    tables["quantiles_by_group"] = df.groupby("group")[cols].quantile(q).unstack(level=-1).round(3)
    df["cphase_min_warmer_than_split"] = df["cphase_min"] > spec["cphase_min_split_K"]
    tables["cphase_split"] = df.groupby(["cphase_min_warmer_than_split", "group"]).agg(
        n=("label", "size"), irw_min_median=("irw_min", "median"), irw_mean_median=("irw_mean", "median"),
        area_km2_median=("area_km2", "median"), glm_sum_median=("glm_sum", "median"),
        margin_below_tracking_threshold_K_median=("irw_min", lambda s: float(np.median(spec["tracking_threshold_K"] - s)))).round(3)
    for col in ("cphase_min", "irw_min"):
        tables[f"positive_fraction_by_{col}_bin"] = df.groupby(pd.cut(df[col], np.arange(180, 240, 2.5)), observed=True).agg(
            n=("label", "size"), positive_fraction=("label", "mean")).round(4)
    tables["cphase_vs_irw"] = pd.DataFrame({
        "pearson_r": [df[["cphase_min", "irw_min"]].corr().iloc[0, 1]],
        "median_cphase_minus_irw_K": [float((df["cphase_min"] - df["irw_min"]).median())]}).round(4)
    tables["by_band_and_group"] = df.groupby(["band", "group"]).agg(
        n=("label", "size"), families=("name", "nunique"), area_km2_median=("area_km2", "median"),
        glm_sum_median=("glm_sum", "median"), glm_density_median=("glm_density", "median"),
        no_flash_fraction=("glm_sum", lambda s: float((s == 0).mean()))).round(4)
    tables["observations"] = pd.DataFrame({
        "duplicate_rows_removed": [df.attrs.get("n_duplicate_rows_removed", 0)],
        "rows_with_abi_fill_values_set_to_nan": [df.attrs.get("n_rows_abi_invalidated", 0)],
        "rows_with_missing_abi": [int(df[[c for c in df.columns if c.split("_")[0] in ("irw", "cphase", "llwv")]].isna().any(axis=1).sum())],
        "observations": [len(df)], "positive_observations": [int(df["label"].sum())],
        "positive_families": [int(df.loc[df["label"] == 1, "name"].nunique())],
        "negative_families": [int(df.loc[df["label"] == 0, "name"].nunique())]})
    tables["observations_by_year"] = df.groupby(["year", "group"]).agg(
        observations=("label", "size"), families=("name", "nunique")).reset_index()
    tables["glm_outage_candidate_scans"] = (df[df["glm_outage"]].groupby("timestamp").size().rename("n_polygons_without_glm")
                                            .reset_index().assign(timestamp=lambda t: t["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")))
    outdir = Path(cfg["output_dir"]) / "describe"
    outdir.mkdir(parents=True, exist_ok=True)
    for k, t in tables.items():
        t.to_csv(outdir / f"{k}.csv")
    return tables

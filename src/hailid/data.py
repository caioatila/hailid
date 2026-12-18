"""Data loading and feature engineering.

Conventions
-----------
- Times are UTC (ISO 8601). ``timestamp`` is the ABI scan time of the observation.
- ``name`` is the TATHU storm-family identifier (read as a string); it is the
  unit of independence for event-level evaluation and the cluster bootstrap.
- ``event`` in the source files is the TATHU event type (spontaneous generation,
  continuity, split, merge). It is *not* a report cluster.
- ``count`` is the number of 2 km x 2 km pixels in the polygon; area = 4 * count km^2.
- In the source files, GLM statistics are NaN when no flash was observed in the
  polygon (the minimum non-missing ``glm_sum`` is 1). With
  ``glm_nan_means_zero: true`` these NaNs are set to 0, except in scans flagged
  as possible GLM outages (every polygon of a crowded scan without flashes),
  which keep NaN.
- In the source files a polygon matched to several hail reports appears once per
  report (identical features, different ``id_relato``). With
  ``deduplicate_observations: true`` each (name, timestamp) observation is kept
  once and its reports are listed in ``id_relatos`` ('6825|6826').
- ``report_offset_min`` (report-timing analysis): for a hail-producing observation, the minutes
  between its scan time and the nearest report it matched (from ``horario_relato``
  in the source files; the matching already required this to be within the
  report's own time uncertainty, at most 30 min). NaN for observations without a report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GLM_COLUMNS = ("glm_mean", "glm_max", "glm_sum")
PIXEL_AREA_KM2 = 4.0
GLM_ACCUMULATION_MIN = 10.0


# pandas' default missing-value markers, applied to every column except ``name``.
DEFAULT_NA = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
              "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]


def _parse_time(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, format="ISO8601")


def read_csv_name_as_text(path: str, usecols=None, **kwargs) -> pd.DataFrame:
    """Read a CSV keeping ``name`` exactly as written (no missing-value detection on it).

    Missing-value detection stays on for every other column. Behaviour does not
    depend on the pandas version (some versions apply NA detection before
    ``converters``, turning a literal 'NA' identifier into NaN).
    """
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if usecols is None or (usecols(c) if callable(usecols) else c in usecols)]
    na = {c: DEFAULT_NA for c in cols if c != "name"}
    df = pd.read_csv(path, usecols=cols, keep_default_na=False, na_values=na, dtype={"name": str}, **kwargs)
    return df


MODEL_COLUMNS = ("count", "irw_min", "irw_mean", "irw_std", "cphase_min", "cphase_mean", "cphase_max", "cphase_std",
                 "llwv_min", "llwv_mean", "llwv_max", "llwv_std", "nae", "glm_mean", "glm_max", "glm_sum", "lat_ct", "label")


MAX_MATCH_OFFSET_MIN = 30.0   # largest report time uncertainty accepted by the original matching


def add_report_offsets(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``report_offset_min``: minutes to the nearest matched report, per observation.

    Computed on the per-report rows of the source files (before deduplication), as
    ``|timestamp - horario_relato|``, then reduced to the minimum over all reports
    matched by the same (name, timestamp) observation, so every copy of an
    observation carries the same value. Rows with ``label`` 0 get NaN. If the
    source file has no ``horario_relato`` column, the column is all NaN.
    """
    out = df.copy()
    if "horario_relato" not in out.columns:
        out["report_offset_min"] = np.nan
        return out
    rt = pd.to_datetime(out["horario_relato"], utc=True, format="ISO8601")
    off = (out["timestamp"] - rt).abs().dt.total_seconds() / 60.0
    off = off.where(pd.to_numeric(out["label"]) == 1)
    out["report_offset_min"] = off.groupby([out["name"], out["timestamp"]]).transform("min")
    if (out["report_offset_min"] > MAX_MATCH_OFFSET_MIN).any():
        raise ValueError(f"report offsets above {MAX_MATCH_OFFSET_MIN:g} min: the matching should not allow them")
    # the report time of the first copy would be kept by deduplication and would look like the nearest one: drop it
    return out.drop(columns="horario_relato")


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (name, timestamp); list all matched reports in ``id_relatos``.

    Raises
    ------
    ValueError
        If rows sharing (name, timestamp) differ in any model feature or label.
    """
    key = ["name", "timestamp"]
    cols = [c for c in MODEL_COLUMNS if c in df.columns]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        spread = df.loc[dup].groupby(key)[cols].nunique(dropna=False).max(axis=1)
        if (spread > 1).any():
            raise ValueError(f"{int((spread > 1).sum())} duplicated observations differ in features or label")
    if "id_relato" in df.columns:
        ids = df.loc[df["id_relato"].notna(), key + ["id_relato"]]
        ids = ids.assign(id_relato=ids["id_relato"].map(_report_id_text))
        joined = ids.drop_duplicates().sort_values(key + ["id_relato"]).groupby(key)["id_relato"].agg("|".join).rename("id_relatos")
    out = df.drop_duplicates(key).copy()
    if "id_relato" in df.columns:
        out = out.merge(joined, left_on=key, right_index=True, how="left")
    out.attrs["n_duplicate_rows_removed"] = int(len(df) - len(out))
    return out.reset_index(drop=True)


def _report_id_text(v) -> str:
    """Report id as text: 6825.0 -> '6825'; non-numeric ids unchanged."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return str(int(f)) if f.is_integer() else str(v)


ABI_CHANNELS = ("irw", "cphase", "llwv")
# Plausibility limits for ABI polygon statistics (K). Not part of the training hash;
# recorded in explain/provenance.json. Changing them requires re-running everything.
ABI_LIMITS = {"bt_min": 160.0, "bt_max": 330.0, "std_max": 50.0}


def invalidate_abi_fill_values(df: pd.DataFrame, bt_min: float = ABI_LIMITS["bt_min"], bt_max: float = ABI_LIMITS["bt_max"],
                               std_max: float = ABI_LIMITS["std_max"]) -> pd.DataFrame:
    """Set a channel's polygon statistics to NaN when they hold fill values.

    Some scans have fill values (65535) or implausible brightness temperatures
    inside a polygon, which contaminate that channel's min/mean/max/std. If any
    of a channel's min, mean or max lies outside [``bt_min``, ``bt_max``] K, or
    its std exceeds ``std_max`` K, all four statistics of that channel become NaN
    (XGBoost treats them as missing). The number of affected rows is stored in
    ``attrs["n_rows_abi_invalidated"]``.
    """
    out = df.copy()
    hit = pd.Series(False, index=df.index)
    for ch in ABI_CHANNELS:
        cols = [f"{ch}_{s}" for s in ("min", "mean", "max", "std") if f"{ch}_{s}" in df.columns]
        if not cols:
            continue
        bad = pd.Series(False, index=df.index)
        for c in cols:
            v = df[c]
            bad |= (v > std_max) if c.endswith("_std") else ((v < bt_min) | (v > bt_max))
        out.loc[bad, cols] = np.nan
        hit |= bad
    out.attrs["n_rows_abi_invalidated"] = int(hit.sum())
    return out


def load_split(path: str, glm_nan_means_zero: bool = True, glm_outage_min_polygons: int | None = 20,
               glm_outage_keep_nan: bool = False, deduplicate_observations: bool = True,
               abi_invalid_to_nan: bool = True) -> pd.DataFrame:
    """Read one CSV of tracked storm observations.

    Parameters
    ----------
    path : str
        CSV of storm observations (see data/README.md for the expected columns).
    glm_nan_means_zero : bool
        Replace NaN in GLM statistics by 0 (no flash observed).
    glm_outage_min_polygons : int or None
        A scan with at least this many polygons, all without GLM data, is
        flagged as a *candidate* GLM outage (``glm_outage``). ``None`` disables flagging.
    glm_outage_keep_nan : bool
        Keep NaN (instead of 0) in flagged scans. Off by default: the heuristic is
        unvalidated, and flagged scans must first be checked against NOAA GLM
        outage notices (``describe`` lists them).
    deduplicate_observations : bool
        Keep one row per (name, timestamp) (see :func:`deduplicate`).
    abi_invalid_to_nan : bool
        Treat ABI statistics holding fill values as missing (see :func:`invalidate_abi_fill_values`).

    Returns
    -------
    pandas.DataFrame
        Observations with UTC ``timestamp``, ``year``, ``area_km2`` and
        ``glm_outage`` columns. The ``geometry`` column is not loaded.
    """
    df = read_csv_name_as_text(path, usecols=lambda c: c not in ("geometry", "Unnamed: 0"), low_memory=False)
    if (df["name"] == "").any():
        raise ValueError(f"{path}: empty storm-family identifiers")
    df["timestamp"] = _parse_time(df["timestamp"])
    df = add_report_offsets(df)
    n_dup = 0
    if deduplicate_observations:
        df = deduplicate(df)
        n_dup = df.attrs["n_duplicate_rows_removed"]
    n_inv = 0
    if abi_invalid_to_nan:
        df = invalidate_abi_fill_values(df)
        n_inv = df.attrs["n_rows_abi_invalidated"]
    df["year"] = df["timestamp"].dt.year.astype(int)
    df["label"] = df["label"].astype(int)
    df["area_km2"] = df["count"].astype(float) * PIXEL_AREA_KM2

    glm_cols = [c for c in GLM_COLUMNS if c in df.columns]
    no_glm = df["glm_sum"].isna() if "glm_sum" in df.columns else pd.Series(False, index=df.index)
    df["glm_outage"] = False
    if glm_outage_min_polygons is not None:
        per_scan = no_glm.groupby(df["timestamp"]).agg(["size", "all"])
        outage_scans = per_scan.index[(per_scan["size"] >= glm_outage_min_polygons) & per_scan["all"]]
        df["glm_outage"] = df["timestamp"].isin(outage_scans)
    if glm_nan_means_zero:
        fill = no_glm & ~(df["glm_outage"] & glm_outage_keep_nan)
        for c in glm_cols:
            df.loc[fill, c] = 0.0
    _check_family_labels(df)
    df = df.reset_index(drop=True)
    df.attrs["n_duplicate_rows_removed"] = n_dup
    df.attrs["n_rows_abi_invalidated"] = n_inv
    return df


def _check_family_labels(df: pd.DataFrame) -> None:
    mixed = df.groupby("name")["label"].nunique()
    if (mixed > 1).any():
        raise ValueError(f"{int((mixed > 1).sum())} storm families carry both labels")


def assert_same_rows(a: pd.DataFrame, b: pd.DataFrame, what: str) -> None:
    """Raise unless two dataset versions contain the same (name, timestamp, label) rows in the same order."""
    ka = a[["name", "timestamp", "label"]].reset_index(drop=True)
    kb = b[["name", "timestamp", "label"]].reset_index(drop=True)
    if len(ka) != len(kb) or not ka.equals(kb):
        raise ValueError(f"{what}: dataset versions do not contain identical rows")


def check_versions_identical_rows(paths_a: list[str], paths_b: list[str]) -> None:
    """Compare only the key columns of two dataset versions (cheap; used before every run)."""
    def keys(paths: list[str]) -> pd.DataFrame:
        k = pd.concat([read_csv_name_as_text(p, usecols=["name", "timestamp", "label"]) for p in paths], ignore_index=True)
        k["timestamp"] = _parse_time(k["timestamp"])
        return k
    assert_same_rows(keys(paths_a), keys(paths_b), "with_nan vs rescued")


def add_glm_density(df: pd.DataFrame) -> pd.DataFrame:
    """Add area-normalised lightning density ``glm_density`` in flashes km^-2 min^-1.

    ``glm_density = glm_sum / (area_km2 * 10 min)``.
    """
    out = df.copy()
    out["glm_density"] = out["glm_sum"] / (out["area_km2"] * GLM_ACCUMULATION_MIN)
    return out


def attach_negative_sources(df: pd.DataFrame, sources_csv: str | None) -> pd.DataFrame:
    """Attach the negative-sample source ('hard', 'soft') or 'pos' to each row.

    Parameters
    ----------
    df : DataFrame
        Observations.
    sources_csv : str or None
        CSV with columns ``name, timestamp, neg_source`` produced by
        ``scripts/export_negative_sources.py``. If None, negatives get 'unknown'.

    Raises
    ------
    ValueError
        If a sources file is given but some negatives are not found in it.
    """
    out = df.copy()
    if sources_csv is None:
        out["neg_source"] = np.where(out["label"] == 1, "pos", "unknown")
        return out
    src = read_csv_name_as_text(sources_csv)
    src["timestamp"] = _parse_time(src["timestamp"])
    src = src.drop_duplicates(["name", "timestamp"])
    out = out.merge(src[["name", "timestamp", "neg_source"]], on=["name", "timestamp"], how="left", validate="many_to_one")
    unknown = (out["label"] == 0) & out["neg_source"].isna()
    if unknown.any():
        raise ValueError(f"{int(unknown.sum())} negative observations have no source in {sources_csv}")
    out["neg_source"] = np.where(out["label"] == 1, "pos", out["neg_source"])
    return out


def select_by_years(df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Return the rows whose UTC year is in ``years``."""
    return df[df["year"].isin(years)]

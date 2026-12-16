"""Export (name, timestamp, neg_source) keys from the original GeoPackages.

Reads the ``systems`` layer of each GeoPackage with the standard-library sqlite3
module (no GIS dependencies) and writes a CSV used by ``data.negative_sources_csv``.

Usage
-----
    python scripts/export_negative_sources.py \
        --hard  <backup>/dados/gpkg/hard_negatives.gpkg \
        --soft  <backup>/dados/gpkg/soft_negatives_MEGAFILE.gpkg \
        --out   interim/negative_sources.csv

The input files are opened read-only.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def read_keys(path: str, source: str) -> pd.DataFrame:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise SystemExit(f"GeoPackage not found: {p}\n(relative paths are resolved from the current directory: {Path.cwd()})")
    con = sqlite3.connect(f"{p.as_uri()}?mode=ro", uri=True)
    try:
        df = pd.read_sql("SELECT name, timestamp FROM systems", con)
    finally:
        con.close()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["name"] = df["name"].astype(str)
    df["neg_source"] = source
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard", required=True)
    ap.add_argument("--soft", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keys = pd.concat([read_keys(a.hard, "hard"), read_keys(a.soft, "soft")], ignore_index=True)
    dup = keys.duplicated(["name", "timestamp"], keep=False)
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} keys appear in both files; resolve before use")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys["timestamp"] = keys["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    keys.to_csv(a.out, index=False)
    print(keys["neg_source"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""Provenance record of each run (versions, commit, configuration hash, input checksums)."""

from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost

from .config import config_hash


def git_commit(path: str | Path) -> str:
    """Current commit hash of the repository containing ``path`` ('-dirty' if modified, 'unknown' if none)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(path), capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(path), capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@lru_cache(maxsize=None)
def sha256_file(path: str) -> str:
    """SHA-256 of a file (cached per process)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_checksums(cfg: dict[str, Any]) -> dict[str, str]:
    """SHA-256 of every input data file named in the configuration."""
    d = cfg["data"]
    files = list(d["train_csv"].values()) + list(d["test_csv"].values())
    if d.get("negative_sources_csv"):
        files.append(d["negative_sources_csv"])
    return {Path(f).name: sha256_file(f) for f in files}


def source_sha256(code_dir: str | Path) -> str:
    """SHA-256 over the package's .py files (names and contents), to tell code copies apart without git."""
    h = hashlib.sha256()
    for p in sorted(Path(code_dir).rglob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def record(cfg: dict[str, Any], code_dir: str | Path) -> dict[str, Any]:
    """Versions, commit, configuration hash, input checksums and UTC start time."""
    return {
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(code_dir),
        "hailid_version": __import__("hailid").__version__,
        "source_sha256": source_sha256(Path(__file__).parent),
        "config_hash": config_hash(cfg),
        "input_sha256": input_checksums(cfg),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "host": platform.node(),
    }

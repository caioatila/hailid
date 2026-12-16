"""Configuration loading and validation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = ("data", "features", "protocol", "seeds", "xgb_common", "hyperparameters", "bootstrap",
                 "evaluation", "experiments", "output_dir")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and validate it.

    Parameters
    ----------
    path : str or Path
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed configuration. Relative data and output paths are resolved
        against the directory containing the configuration file.

    Raises
    ------
    KeyError
        If a required top-level key is missing.
    ValueError
        If the year partitions overlap or are not in temporal order.
    """
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing configuration keys: {missing}")

    base = path.parent

    def _resolve(p: str | None) -> str | None:
        if p is None:
            return None
        pp = Path(p)
        return str(pp if pp.is_absolute() else (base / pp).resolve())

    data = cfg["data"]
    for split in ("train_csv", "test_csv"):
        data[split] = {k: _resolve(v) for k, v in data[split].items()}
    data["negative_sources_csv"] = _resolve(data.get("negative_sources_csv"))
    cfg["output_dir"] = _resolve(cfg["output_dir"])
    _validate_years(cfg["protocol"])
    return cfg


def _validate_years(proto: dict[str, Any]) -> None:
    fit, val, final, test = (set(proto[k]) for k in ("fit_years", "val_years", "final_train_years", "test_years"))
    if fit & val or fit & test or val & test:
        raise ValueError("fit, validation and test years must be disjoint")
    if final & test:
        raise ValueError("final training years must not include test years")
    if final != fit | val:
        raise ValueError("final training years must be exactly fit years + validation years")
    if not (max(fit) < min(val) and max(val) < min(test)):
        raise ValueError("partitions must be in temporal order: fit < validation < test")


def config_hash(cfg: dict[str, Any]) -> str:
    """Short hash of the scientific configuration.

    File paths and the output directory are excluded so that the same
    experiment run on different machines has the same hash.
    """
    c = copy.deepcopy(cfg)
    c.get("data", {}).pop("train_csv", None)
    c.get("data", {}).pop("test_csv", None)
    c.get("data", {}).pop("negative_sources_csv", None)
    c.pop("output_dir", None)
    blob = json.dumps(c, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

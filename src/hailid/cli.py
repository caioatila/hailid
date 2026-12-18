"""Command-line entry point.

Examples
--------
    python -m hailid.cli describe  --config configs/revision.yaml
    python -m hailid.cli run       --config configs/revision.yaml --only resc__H_resc --seeds 0
    python -m hailid.cli run       --config configs/revision.yaml
    python -m hailid.cli baselines --config configs/revision.yaml
    python -m hailid.cli evaluate  --config configs/revision.yaml
    python -m hailid.cli compare   --config configs/revision.yaml
    python -m hailid.cli explain   --config configs/revision.yaml   # EXP-06, after run
    python -m hailid.cli all       --config configs/revision.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import load_config
from .explain import explain
from .experiments import compare, describe, evaluate_run, flatten_evaluation, run_baselines, run_grid, summarise_seeds


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the requested stage(s)."""
    ap = argparse.ArgumentParser(prog="hailid")
    ap.add_argument("command", choices=["describe", "run", "baselines", "evaluate", "compare", "explain", "all"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None, help="comma-separated run ids")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds (default: all in config)")
    ap.add_argument("--hide-test", action="store_true", help="run: print validation (2023) CSI instead of test scores")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    only = a.only.split(",") if a.only else None
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None

    if a.command in ("describe", "all"):
        describe(cfg)
    if a.command in ("run", "all"):
        table = run_grid(cfg, only, seeds, hide_test=a.hide_test)
        if not (only or seeds) and not table.empty:
            summarise_seeds(table).to_csv(out / "grid_summary_across_seeds.csv", index=False)
    baseline_ids: list[str] = []
    if a.command in ("baselines", "all"):
        baseline_ids = run_baselines(cfg)
    if a.command in ("evaluate", "all"):
        run_ids = [r["id"] for r in cfg["experiments"]["grid"]]
        run_ids += sorted(p.name for p in (out / "runs").glob("baseline__*")) if (out / "runs").exists() else baseline_ids
        frames = []
        for rid in run_ids:
            if only and rid not in only:
                continue
            for seed in (seeds or cfg["evaluation"]["seeds_to_evaluate"]):
                if (out / "runs" / rid / f"seed{seed:02d}" / "run.json").exists():
                    frames.append(flatten_evaluation(evaluate_run(cfg, rid, seed)))
        if frames:
            pd.concat(frames).to_csv(out / "evaluation_long.csv", index=False)
    if a.command in ("compare", "all"):
        compare(cfg)
    if a.command in ("explain", "all"):
        explain(cfg, only, seeds)


if __name__ == "__main__":
    main()

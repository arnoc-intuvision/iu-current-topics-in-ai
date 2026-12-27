"""Evaluate every fine-tuning checkpoint to see when clean performance is lost.

Usage: python scripts/analysis/eval_ladder.py --dir runs/probe_s12c --tag S1.2c
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from eval_arm import eval_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=4242)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--split", default="test", help="evaluation split: test (reporting) or val (checkpoint selection)"
    )
    args = parser.parse_args()

    checkpoints = sorted(args.dir.glob(f"ckpt_{args.tag}_seed*_s*.zip"))
    checkpoints += sorted(args.dir.glob(f"sac_{args.tag}_seed*.zip"))  # final models
    assert checkpoints, f"no checkpoints in {args.dir}"
    labels = [f"{path.stem}|{args.tag}" for path in checkpoints]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(eval_model, str(path), label, args.episodes, args.eval_seed, args.split)
            for path, label in zip(checkpoints, labels)
        ]
        rows = [row for future in futures for row in future.result()]

    df = pd.DataFrame(rows)
    df = df.rename(columns={"arm": "model"})
    df[["model_name", "tag"]] = df["model"].str.split("|", expand=True)
    df["seed"] = df["model_name"].str.extract(r"seed(\d+)").astype(int)
    step = df["model_name"].str.extract(r"_s(\d{6})$")[0]
    df["step"] = pd.to_numeric(step, errors="coerce").fillna(100000.0)
    suffix = "" if args.split == "test" else f"_{args.split}"
    out_path = args.dir / f"results_{args.tag}_ladder{suffix}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(df)} rows, {df.model_name.nunique()} models, split={args.split})\n")

    costs = df.groupby(["model_name", "step", "seed", "fault", "severity"]).agg(cost=("cost", "mean")).reset_index()

    # Reference costs of the study arms
    protocol = pd.read_parquet(ROOT / "runs" / "protocol" / "results.parquet")
    protocol_costs = protocol.groupby(["arm", "seed", "fault", "severity"]).agg(cost=("cost", "mean")).reset_index()
    anchors = {}
    for arm in ["S0", "S1"]:
        clean = protocol_costs[(protocol_costs.arm == arm) & (protocol_costs.fault == "none")].cost.mean()
        f1_severe = protocol_costs[
            (protocol_costs.arm == arm) & (protocol_costs.fault == "F1") & (protocol_costs.severity == 3)
        ].cost.mean()
        f6a_severe = protocol_costs[
            (protocol_costs.arm == arm) & (protocol_costs.fault == "F6a") & (protocol_costs.severity == 3)
        ].cost.mean()
        anchors[arm] = (clean, f1_severe, f6a_severe)

    print(
        f"{'step':>7} {'clean':>8} {'meanFault':>9} {'worstFault':>10} {'F1s3':>8} {'F6a3':>8}   anchors: S0 clean {anchors['S0'][0]:,.0f} F1s3 {anchors['S0'][1]:,.0f} F6a3 {anchors['S0'][2]:,.0f} | S1 clean {anchors['S1'][0]:,.0f} F1s3 {anchors['S1'][1]:,.0f} F6a3 {anchors['S1'][2]:,.0f}"
    )
    for step_value in sorted(costs.step.unique()):
        step_costs = costs[costs.step == step_value]
        clean = step_costs[step_costs.fault == "none"].groupby("seed").cost.mean()
        f1_severe = step_costs[(step_costs.fault == "F1") & (step_costs.severity == 3)].groupby("seed").cost.mean()
        f6a_severe = step_costs[(step_costs.fault == "F6a") & (step_costs.severity == 3)].groupby("seed").cost.mean()
        faults = step_costs[step_costs.fault != "none"].groupby(["seed", "fault", "severity"]).cost.mean()
        per_seed_mean = faults.groupby("seed").mean()
        per_seed_worst = faults.groupby("seed").max()
        print(
            f"{step_value / 1000:>6.0f}k {clean.mean():>8,.0f} {per_seed_mean.mean():>9,.0f} "
            f"{per_seed_worst.mean():>10,.0f} {f1_severe.mean():>8,.0f} {f6a_severe.mean():>8,.0f}"
        )


if __name__ == "__main__":
    main()

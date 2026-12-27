"""Extend the seasonal evaluation to nine weeks. Run after eval_seasonal.py.

Adds two winter weeks from the validation split and drops a near-duplicate June week.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import eval_seasonal as es

WEEKS = [(29184, "jun-val-winter"), (35904, "aug-val-winter")]


def main() -> None:
    tasks = []
    for start, month in WEEKS:
        tasks.append(("idle", None, None, None, start, month))
        tasks.append(("B0", "B0", None, None, start, month))
        tasks.append(("mpc", None, None, None, start, month))
        for arm in ["S0", "S1", "S2", "S3"]:
            reliability = {"S2": "S2", "S3": "S3"}.get(arm)
            head_path = str(ROOT / "runs" / "protocol" / "reliability_head.pt") if arm == "S3" else None
            for seed in range(10):
                tasks.append(
                    (
                        arm,
                        str(ROOT / "runs" / "protocol" / f"sac_{arm}_seed{seed}.zip"),
                        reliability,
                        head_path,
                        start,
                        month,
                    )
                )
    print(f"{len(tasks)} tasks x 22 conditions")

    rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=es._init_worker) as pool:
        for i, task_rows in enumerate(pool.map(es.evaluate_task, tasks), 1):
            rows.extend(task_rows)
            if i % 40 == 0:
                print(f"  {i}/{len(tasks)}")
    winter_weeks = pd.DataFrame(rows)
    test_weeks = pd.read_parquet(ROOT / "runs" / "protocol" / "results_seasonal.parquet")
    nine_weeks = pd.concat([test_weeks, winter_weeks], ignore_index=True)
    nine_weeks = nine_weeks[nine_weeks["start"] != 30530]  # overlaps the other June week
    out_path = ROOT / "runs" / "protocol" / "results_seasonal9.parquet"
    nine_weeks.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(nine_weeks)} rows, {nine_weeks.start.nunique()} weeks)")


if __name__ == "__main__":
    main()

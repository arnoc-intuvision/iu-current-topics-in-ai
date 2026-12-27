"""Seasonal evaluation of all trained models, idle, B0 and MPC on the same eight test weeks.

Usage: python scripts/analysis/eval_seasonal.py --workers 8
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

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"
CONDITIONS = [("none", 0)] + [(f, s) for f in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"] for s in [1, 2, 3]]
SEED = 4243

_WORKER_STATE: dict = {}


def _init_worker():
    """Load configuration and MPC forecast once per worker process."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import yaml as _yaml

    from sacbess.env.config import EnvConfig

    with open(CONFIG) as f:
        _WORKER_STATE["config"] = EnvConfig.from_dict(_yaml.safe_load(f))
    from mpc_comparator import Forecast

    _WORKER_STATE["fc"] = Forecast()


def stratified_starts() -> list[tuple[int, str]]:
    """Draw one test week per available month and two for June."""
    canonical = pd.read_parquet(CANONICAL)
    starts = pd.read_parquet(CANONICAL.parent / "episode_starts.parquet")
    test_starts = starts[starts["split"] == "test"].start_idx.to_numpy()
    months = canonical.index[test_starts].to_period("M")
    rng = np.random.default_rng(SEED)
    picks, used = [], set()
    for period in [
        "2025-09",
        "2025-12",
        "2026-01",
        "2026-02",
        "2026-03",
        "2026-04",
        "2026-06",
        "2026-06",
    ]:
        candidates = test_starts[months == pd.Period(period, "M")]
        assert len(candidates) > 0, period
        while True:
            start = int(candidates[rng.integers(len(candidates))])
            if start not in used:
                used.add(start)
                picks.append((start, "jun-winter" if period == "2026-06" else period[:7]))
                break
    return picks


def evaluate_task(task):
    """Run one policy on one week under all 22 fault conditions."""
    kind, model_path, reliability, head_path, start, month = task
    config = _WORKER_STATE["config"]
    soc_seed = 10_000 + start
    rows = []
    if kind == "mpc":
        from mpc_comparator import mpc_episode

        for fault, severity in CONDITIONS:
            result = mpc_episode(
                config,
                None if fault == "none" else fault,
                severity,
                start,
                soc_seed,
                guard=False,
                forecast=_WORKER_STATE["fc"],
            )
            rows.append((kind, fault, severity, result["cost"], result["energy"], result["demand"]))
        return [
            {
                "policy": k,
                "fault": f,
                "severity": s,
                "start": start,
                "month": month,
                "cost": c,
                "energy": e,
                "demand": d,
            }
            for k, f, s, c, e, d in rows
        ]

    import numpy as np

    from stable_baselines3 import SAC

    from sacbess.env.baselines import B0Policy
    from sacbess.factory import build_env

    model = SAC.load(model_path, device="cpu") if model_path and model_path != "B0" else None
    b0 = B0Policy(config.battery.max_power_kw) if model_path == "B0" else None
    for fault, severity in CONDITIONS:
        env = build_env(
            CANONICAL,
            config,
            "test",
            fault=(None if fault == "none" else fault),
            severity=severity,
            reliability=reliability,
            head_path=head_path,
            dispatch_features=True,
        )
        obs, info = env.reset(seed=soc_seed, options={"start_idx": int(start)})
        for _ in range(config.episode_steps):
            if model is not None:
                action = model.predict(obs, deterministic=True)[0]
            elif b0 is not None:
                action = b0.action(env.unwrapped)
            else:
                action = np.zeros(1)
            obs, _, _, _, info = env.step(action)
        rows.append(
            (
                kind,
                fault,
                severity,
                info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
                info["episode_energy_cost_zar"],
                info["episode_demand_charge_zar"],
            )
        )
    return [
        {"policy": k, "fault": f, "severity": s, "start": start, "month": month, "cost": c, "energy": e, "demand": d}
        for k, f, s, c, e, d in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    picks = stratified_starts()
    print("stratified test weeks (start_idx, month):")
    for start_idx, month_label in picks:
        print(f"  {start_idx:>6}  {month_label}")

    tasks = []
    for start, month in picks:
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
    print(f"{len(tasks)} tasks x {len(CONDITIONS)} conditions = {len(tasks) * len(CONDITIONS)} rollouts")

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        for i, task_rows in enumerate(pool.map(evaluate_task, tasks), 1):
            rows.extend(task_rows)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)} tasks")
    df = pd.DataFrame(rows)
    out_path = ROOT / "runs" / "protocol" / "results_seasonal.parquet"
    df.to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()

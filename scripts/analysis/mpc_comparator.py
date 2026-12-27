"""Model predictive control baseline, used by eval_seasonal.py.

Every 30 minutes it solves the oracle LP over the next 24 hours with a load forecast
based on the current, possibly corrupted, meter readings.

Usage: python scripts/analysis/mpc_comparator.py
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import yaml

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"
HORIZON = 96  # 24 h


class Forecast:
    """Net-load forecast: historical profile plus the current deviation from it."""

    def __init__(self):
        from sacbess.data.splits import build_splits, row_split_mask
        from sacbess.reliability.features import SitePriors

        canonical = pd.read_parquet(CANONICAL)
        weeks = build_splits(canonical, embargo_steps=96, seed=0)
        train_mask = row_split_mask(canonical, weeks, "train")
        priors = SitePriors.fit(canonical, train_mask)
        week_quarter = (
            canonical.index.dayofweek.to_numpy() * 96
            + canonical.index.hour.to_numpy() * 4
            + canonical.index.minute.to_numpy() // 15
        )
        self.clim = priors.profile_pm0_a[week_quarter] + priors.profile_pm0_b[week_quarter]
        self.n = len(canonical)

    def forecast_net_load(self, pos: int, horizon: int, anomaly: float) -> np.ndarray:
        rows = np.arange(pos, min(pos + horizon, self.n))
        padding = np.full(horizon - len(rows), rows[-1] if len(rows) else pos)
        rows = np.concatenate([rows, padding])
        return np.maximum(self.clim[rows] + anomaly, -50.0)


def mpc_episode(config, fault, severity, start, seed, guard: bool, forecast: Forecast, horizon: int = HORIZON) -> dict:
    """Run MPC for one week and return its cost."""
    from sacbess.factory import build_env

    cfg = dataclasses.replace(config, charge_guard=guard) if guard else config
    env = build_env(CANONICAL, cfg, "test", fault=fault, severity=severity, scale=False)
    obs, info = env.reset(seed=seed, options={"start_idx": int(start)})
    core = env.unwrapped
    max_power_kw = config.battery.max_power_kw

    from oracle_bound import solve_episode

    last_net_kw = None
    plan = [0.0]
    done_steps = 0
    while done_steps < config.episode_steps:
        pos = core.pos
        net_reading_kw = float(obs[1] + obs[2])
        if np.isfinite(net_reading_kw):
            last_net_kw = net_reading_kw
        if pos % 2 == 0:  # replan every 30 min
            anomaly = (last_net_kw - forecast.clim[pos]) if last_net_kw is not None else 0.0
            tariff = np.resize(core.tariff[pos : pos + horizon], horizon)
            solution = solve_episode(
                forecast.forecast_net_load(pos, horizon, anomaly),
                tariff,
                float(core._running_peak_kw),
                core.battery.soc,
                cfg,
                start_idx=pos,
                return_actions=True,
                min_final_soc=core.battery.soc,
            )
            plan = solution["actions_kw"]  # positive = charge, opposite to the env
            power_kw = -plan[0]
        else:
            power_kw = -(plan[1] if len(plan) > 1 else 0.0)
        obs, _, terminated, truncated, info = env.step(np.array([power_kw / max_power_kw]))
        done_steps += 1
    return {
        "cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
        "energy": info["episode_energy_cost_zar"],
        "demand": info["episode_demand_charge_zar"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()

    from sacbess.env.config import EnvConfig

    with open(CONFIG) as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    forecast = Forecast()

    starts_all = pd.read_parquet(CANONICAL.parent / "episode_starts.parquet")
    test_starts = starts_all.loc[starts_all["split"] == "test", "start_idx"].to_numpy()

    # Clean data, same episodes as probe_eval.py
    rng = np.random.default_rng(4242)
    starts = rng.choice(test_starts, size=args.episodes, replace=True)
    seeds = [int(10_000 + int(start)) for start in starts]
    print(f"== clean head-to-head: {args.episodes} matched episodes ==")
    probe_results = pd.read_csv(ROOT / "runs" / "probe_1k" / "probe_eval.csv").set_index("policy")
    idle_cost = float(probe_results.loc["idle", "cost"])
    b0_cost = float(probe_results.loc["b0", "cost"])
    rl_costs = probe_results.loc[[i for i in probe_results.index if i.startswith("sac_")], "cost"]
    rl_best = float(rl_costs.min())
    rl_mean = float(rl_costs.mean())
    for guard in (False, True):
        rows = [mpc_episode(config, None, 0, start, seed, guard, forecast) for start, seed in zip(starts, seeds)]
        cost = np.mean([r["cost"] for r in rows])
        demand = np.mean([r["demand"] for r in rows])
        name = "MPC+guard" if guard else "MPC vanilla"
        print(
            f"  {name:>10}: cost {cost:>9,.0f} (demand {demand:>7,.0f})  "
            f"savings vs idle {100 * (1 - cost / idle_cost):5.1f}%"
        )
    print(f"  {'B0':>10}: cost {b0_cost:>9,.0f}  savings {100 * (1 - b0_cost / idle_cost):5.1f}%")
    print(f"  {'RL best':>10}: cost {rl_best:>9,.0f}  savings {100 * (1 - rl_best / idle_cost):5.1f}%")
    print(f"  {'RL mean':>10}: cost {rl_mean:>9,.0f}  savings {100 * (1 - rl_mean / idle_cost):5.1f}%  (10 seeds)")

    # All fault conditions, same episodes as run_protocol.py
    print("\n== retained performance under corruption (official 2 episodes) ==")
    protocol_rng = np.random.default_rng(4242)
    protocol_starts = protocol_rng.choice(test_starts, size=2, replace=True)
    protocol_seeds = [4242 + 1000 + i for i in range(2)]
    conditions = [("none", 0)] + [
        (f, start) for f in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"] for start in [1, 2, 3]
    ]
    out_rows = []
    clean_cost = {guard_option: None for guard_option in (False, True)}
    for fault, severity in conditions:
        row = {"cond": "none" if fault == "none" else f"{fault}{severity}"}
        for guard in (False, True):
            rows = [
                mpc_episode(config, fault, severity, start, seed, guard, forecast)
                for start, seed in zip(protocol_starts, protocol_seeds)
            ]
            mean_cost = float(np.mean([r["cost"] for r in rows]))
            row["MPC+guard" if guard else "MPC"] = mean_cost
            if fault == "none":
                clean_cost[guard] = mean_cost
        out_rows.append(row)
    df = pd.DataFrame(out_rows)
    df["MPC_retained"] = clean_cost[False] / df["MPC"]
    df["MPCg_retained"] = clean_cost[True] / df["MPC+guard"]
    protocol = pd.read_parquet(ROOT / "runs" / "protocol" / "results.parquet")
    protocol_costs = protocol.groupby(["arm", "seed", "fault", "severity"]).agg(cost=("cost", "mean")).reset_index()
    for arm in ["S0", "S1"]:
        arm_rows = protocol_costs[protocol_costs.arm == arm]
        arm_clean = arm_rows[arm_rows.fault == "none"].cost.mean()
        arm_retained = []
        for fault, severity in conditions[1:]:
            arm_corrupted = arm_rows[(arm_rows.fault == fault) & (arm_rows.severity == severity)].cost.mean()
            arm_retained.append(arm_clean / arm_corrupted)
        df[f"{arm}_retained"] = [np.nan] + arm_retained
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    out_path = ROOT / "runs" / "mpc_comparator.csv"
    df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

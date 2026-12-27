"""Compare trained SAC models with B0 and idle on identical clean test weeks.

Usage: python scripts/analysis/probe_eval.py --dir runs/probe_1k --episodes 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"


def rollout(env, policy, start, seed, config):
    """Run one policy for one week and return cost and behaviour statistics."""
    obs, info = env.reset(seed=seed, options={"start_idx": int(start)})
    n_steps = config.episode_steps
    charge_kwh = discharge_kwh = guard_steps = floor_steps = 0
    for _ in range(n_steps):
        obs, _, _, _, info = env.step(policy(env, obs))
        charge_kwh += info["charge_kw"] * config.dt_h
        discharge_kwh += info["discharge_kw"] * config.dt_h
        guard_steps += info["guard_clamped_kw"] > 1e-9
        if info["clipped"] and info["action_desired_kw"] > 0 and info["soc"] <= config.battery.min_soc + 1e-9:
            floor_steps += 1
    return {
        "cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
        "energy": info["episode_energy_cost_zar"],
        "demand": info["episode_demand_charge_zar"],
        "chg_kwh": charge_kwh,
        "dis_kwh": discharge_kwh,
        "guard_pct": 100 * guard_steps / n_steps,
        "floor_pct": 100 * floor_steps / n_steps,
        "soc_final": info["soc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=ROOT / "runs" / "probe_guard")
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()

    from sacbess.env.baselines import B0Policy
    from sacbess.env.config import EnvConfig
    from sacbess.env.microgrid_env import MicrogridEnv
    from sacbess.factory import build_env

    with open(CONFIG) as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    env = MicrogridEnv(CANONICAL, config, "test")

    starts_all = pd.read_parquet(CANONICAL.parent / "episode_starts.parquet")
    test_starts = starts_all.loc[starts_all["split"] == "test", "start_idx"].to_numpy()
    rng = np.random.default_rng(4242)
    starts = rng.choice(test_starts, size=args.episodes, replace=True)
    seeds = [int(10_000 + int(start)) for start in starts]

    idle_policy = lambda env, obs: np.zeros(1)
    b0 = B0Policy(config.battery.max_power_kw)
    b0_policy = lambda env, obs: b0.action(env)

    from stable_baselines3 import SAC

    models = sorted(args.dir.glob("sac_*.zip"))
    assert models, f"no models in {args.dir}"

    idle_rows = [rollout(env, idle_policy, start, seed, config) for start, seed in zip(starts, seeds)]
    b0_rows = [rollout(env, b0_policy, start, seed, config) for start, seed in zip(starts, seeds)]
    sac_rows = {}
    for model_path in models:
        model = SAC.load(model_path, device="cpu")
        # Use the same observation the model was trained on
        use_features = model.observation_space.shape[-1] > 22
        eval_env = build_env(
            CANONICAL,
            config,
            "test",
            fault=None,
            severity=0,
            reliability=None,
            scale=True,
            time_limit=False,
            dispatch_features=use_features,
        )
        sac_policy = lambda env, obs: model.predict(obs, deterministic=True)[0]
        sac_rows[model_path.stem] = [
            rollout(eval_env, sac_policy, start, seed, config) for start, seed in zip(starts, seeds)
        ]

    idle_costs = np.array([row["cost"] for row in idle_rows])
    b0_costs = np.array([row["cost"] for row in b0_rows])
    idle_mean = idle_costs.mean()

    def iqm(x):
        x = np.sort(np.asarray(x))
        ci_low, ci_high = int(np.ceil(len(x) * 0.25)), int(np.ceil(len(x) * 0.75))
        return float(x[ci_low:ci_high].mean())

    print(f"episodes: {args.episodes} (test split, identical starts/SoC across policies)\n")
    print(
        f"{'policy':>14} {'mean cost':>10} {'IQM':>10} {'sav vs idle':>11} "
        f"{'chg kWh/wk':>11} {'dis kWh/wk':>11} {'guard%':>7} {'floor%':>7}"
    )
    print("-" * 92)
    print(
        f"{'idle':>14} {idle_mean:>10,.0f} {iqm(idle_costs):>10,.0f} {'--':>11} "
        f"{0:>11.0f} {0:>11.0f} {0:>7.1f} {0:>7.1f}"
    )
    print(
        f"{'B0 rule floor':>14} {b0_costs.mean():>10,.0f} {iqm(b0_costs):>10,.0f} "
        f"{100 * (1 - b0_costs.mean() / idle_mean):>10.1f}% "
        f"{np.mean([row['chg_kwh'] for row in b0_rows]):>11.0f} "
        f"{np.mean([row['dis_kwh'] for row in b0_rows]):>11.0f} "
        f"{np.mean([row['guard_pct'] for row in b0_rows]):>7.1f} "
        f"{np.mean([row['floor_pct'] for row in b0_rows]):>7.1f}"
    )

    seed_costs, seed_savings = [], []
    for name, rows in sac_rows.items():
        costs = np.array([row["cost"] for row in rows])
        seed_costs.append(costs.mean())
        seed_savings.append(100 * (1 - costs.mean() / idle_mean))
        print(
            f"{name:>14} {costs.mean():>10,.0f} {iqm(costs):>10,.0f} {100 * (1 - costs.mean() / idle_mean):>10.1f}% "
            f"{np.mean([row['chg_kwh'] for row in rows]):>11.0f} "
            f"{np.mean([row['dis_kwh'] for row in rows]):>11.0f} "
            f"{np.mean([row['guard_pct'] for row in rows]):>7.1f} "
            f"{np.mean([row['floor_pct'] for row in rows]):>7.1f}"
        )

    seed_costs, seed_savings = np.array(seed_costs), np.array(seed_savings)
    best = list(sac_rows)[int(np.argmin(seed_costs))]
    best_costs = np.array([row["cost"] for row in sac_rows[best]])

    print("\n=== RL vs B0 (paired per-episode, best seed + all-seed mean) ===")
    difference = b0_costs - best_costs
    boot_rng = np.random.default_rng(0)
    boot_means = [difference[boot_rng.choice(len(difference), len(difference))].mean() for _ in range(10_000)]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    verdict = "RL BETTER" if ci_low > 0 else ("RL WORSE" if ci_high < 0 else "no significant difference")
    print(
        f"  best seed ({best}): mean RL-B0 = {-difference.mean():+,.0f} ZAR/wk "
        f"[CI {-np.percentile(boot_means, 97.5):+,.0f}, {-np.percentile(boot_means, [2.5])[0]:+,.0f}]  -> {verdict}"
    )
    print(
        f"  all-seed mean savings vs idle: {seed_savings.mean():.1f}% (B0 {100 * (1 - b0_costs.mean() / idle_mean):.1f}%, "
        f"idle 0%, oracle ref 16.9%)"
    )
    print(
        f"  seed spread (savings): min {seed_savings.min():.1f}%  max {seed_savings.max():.1f}%  "
        f"seeds beating B0: {(seed_costs < b0_costs.mean()).sum()}/{len(seed_costs)}"
    )

    summary = pd.DataFrame(
        [{"policy": "idle", **{k: np.mean([row[k] for row in idle_rows]) for k in idle_rows[0]}}]
        + [{"policy": "b0", **{k: np.mean([row[k] for row in b0_rows]) for k in b0_rows[0]}}]
        + [
            {"policy": k, **{column: np.mean([row[column] for row in v]) for column in v[0]}}
            for k, v in sac_rows.items()
        ]
    )
    out_path = args.dir / "probe_eval.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

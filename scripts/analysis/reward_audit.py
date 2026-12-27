"""Checks what the reward signal teaches the agent on clean test data.

Part 1: demand charge without a battery. Part 2: unguarded charging versus B0.
Part 3: reward of charge and discharge steps. Part 4: savings possible without charging.

Usage: python scripts/analysis/reward_audit.py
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
import yaml

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"


def load():
    """Return the canonical data, configuration and test start rows."""
    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    from sacbess.env.config import EnvConfig

    config = EnvConfig.from_dict(config)
    df = pd.read_parquet(CANONICAL)
    starts = pd.read_parquet(CANONICAL.parent / "episode_starts.parquet")
    test = starts.loc[starts["split"] == "test", "start_idx"].to_numpy()
    return df, config, test


def window_imports(import_kwh, start_idx):
    """Mean import in kW per 30-minute window, using the environment's window rule."""
    windows = []
    t, window_kwh = 0, 0.0
    while t < len(import_kwh):
        if (start_idx + t) % 2 == 0:
            window_kwh = import_kwh[t]
            if t + 1 >= len(import_kwh):
                break
            window_kwh += import_kwh[t + 1]
            windows.append(window_kwh / 0.5)
            t += 2
        else:
            window_kwh = import_kwh[t]
            windows.append(window_kwh / 0.5)
            t += 1
    return np.array(windows)


def run_policy(start, seed, kind, rng_seed=None):
    """Run naive charging, B0 or a random policy for one week."""
    from sacbess.env.baselines import B0Policy
    from sacbess.env.microgrid_env import MicrogridEnv

    with open(CONFIG) as f:
        config = yaml.safe_load(f)
    from sacbess.env.config import EnvConfig

    config = EnvConfig.from_dict(config)
    env = MicrogridEnv(CANONICAL, config, "test")
    obs, info = env.reset(seed=seed, options={"start_idx": int(start)})
    b0 = B0Policy(config.battery.max_power_kw)
    rng = np.random.default_rng(rng_seed)
    records = []
    for t in range(config.episode_steps):
        if kind == "naive_chg":
            action = -1.0 if (env.slots[env.pos] == "o" and env.battery.soc < 0.95) else 0.0
        elif kind == "b0":
            action = float(b0.action(env).reshape(-1)[0])
        else:
            action = float(rng.uniform(-1, 1))
        obs, reward, _, _, info = env.step(np.array([action]))
        records.append(
            (action, info["energy_cost_zar"], info["demand_charge_zar"], reward, info["action_applied_kw"], env.pos - 1)
        )
    record_array = np.array(records, dtype=float)
    out = {
        "start": int(start),
        "policy": kind,
        "cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
        "energy": info["episode_energy_cost_zar"],
        "demand": info["episode_demand_charge_zar"],
    }
    if kind == "random":
        action, energy_cost, demand_cost, reward, applied_kw, position = record_array.T
        is_charge, is_discharge = action < -0.05, action > 0.05
        paid = demand_cost > 1e-9
        out.update(
            {
                "chg_steps": int(is_charge.sum()),
                "dis_steps": int(is_discharge.sum()),
                "chg_steps_paid": int((paid & is_charge).sum()),
                "dis_steps_paid": int((paid & is_discharge).sum()),
                "n_windows_paid": int(paid.sum()),
                "reward_med": float(np.median(reward)),
                "reward_std": float(reward.std()),
                "reward_min": float(reward.min()),
                "mean_r_chg": float(reward[is_charge].mean()),
                "mean_r_dis": float(reward[is_discharge].mean()),
                "max_demand_zar": float(demand_cost.max()),
                "paid_on_pairclose_frac": float(np.mean(position[paid] % 2 == 1)) if paid.any() else 0.0,
            }
        )
    return out


def run_job(args):
    start, seed, kind, rng_seed = args
    try:
        return run_policy(start, seed, kind, rng_seed)
    except Exception as e:
        return {"start": start, "policy": kind, "error": str(e)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=120)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "protocol" / "reward_audit.csv")
    args = parser.parse_args()

    df, config, test_starts = load()
    n = config.episode_steps

    # Part 1: demand charge of the idle battery
    load_kw = df["load_kw_true"].to_numpy()
    pv_kw = df["pv_kw_true"].to_numpy()
    tariff = df["tariff_zar_kwh"].to_numpy()
    month_peak_kw = df["month_to_date_peak_kw"].to_numpy()
    net = load_kw - pv_kw
    idle_imp_kwh = np.maximum(net, 0.0) * config.dt_h
    idle_energy = idle_imp_kwh * tariff
    idle_cost, slack, idle_demand = [], [], []
    for start in test_starts:
        energy = idle_energy[start : start + n].sum()
        windows = window_imports(idle_imp_kwh[start : start + n], start)
        initial_peak_kw = month_peak_kw[start]
        demand = (
            config.demand_charge_rate_zar_per_kw * max(0.0, windows.max() - initial_peak_kw) if len(windows) else 0.0
        )
        idle_demand.append(demand)
        idle_cost.append(energy + demand)
        slack.append(initial_peak_kw - windows.max())
    idle_cost, idle_demand, slack = map(np.array, (idle_cost, idle_demand, slack))
    print("== Part 1: demand-charge term vs a no-BESS site (all %d test starts) ==" % len(test_starts))
    print(f"  episodes where IDLE pays any demand charge: {(idle_demand > 1e-9).sum()}")
    print(f"  idle demand charge: mean {idle_demand.mean():.1f}  max {idle_demand.max():.1f} ZAR/wk")
    print(
        f"  slack mtd0 - max idle import window: median {np.median(slack):.0f} kW  "
        f"q10 {np.quantile(slack, 0.1):.0f}  min {slack.min():.0f} kW"
    )

    # Parts 2 and 3: policy rollouts on a sample of weeks
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(test_starts, size=min(args.sample, len(test_starts)), replace=False))
    jobs = []
    for i, start in enumerate(sample):
        seed = 10_000 + int(start)
        jobs.append((int(start), seed, "naive_chg", None))
        jobs.append((int(start), seed, "b0", None))
        jobs.append((int(start), seed, "random", int(start)))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_job, jobs, chunksize=3):
            rows.append(result)
    rollouts = pd.DataFrame(rows)
    if "error" in rollouts:
        errors = rollouts[rollouts["error"].notna()]
        if len(errors):
            print(f"  ({len(errors)} rollout errors, e.g. {errors.iloc[0]['error']!r})")
        rollouts = rollouts[rollouts["error"].isna()].drop(columns=["error"])
    if rollouts["cost"].isna().any():
        rollouts = rollouts[rollouts["cost"].notna()]

    print("\n== Part 2: unguarded off-peak charge vs B0 (same %d starts, matched SoC/seed) ==" % len(sample))
    idle_map = dict(zip(test_starts, idle_cost))
    sample_idle = np.array([idle_map[start] for start in sample])
    for kind in ["naive_chg", "b0"]:
        policy_rows = rollouts[rollouts.policy == kind]
        extra = policy_rows["cost"].mean() - sample_idle.mean()
        print(
            f"  {kind:>10}: cost {policy_rows['cost'].mean():>10,.0f}  energy {policy_rows['energy'].mean():>9,.0f}  "
            f"demand {policy_rows['demand'].mean():>10,.0f}  extra-vs-idle {extra:>9,.0f} ZAR/wk  "
            f"(demand share {100 * policy_rows['demand'].mean() / max(extra, 1):.0f}%)"
        )

    random_rows = rollouts[rollouts.policy == "random"]
    print("\n== Part 3: random-policy reward structure (%d episodes) ==" % len(random_rows))
    if len(random_rows) and "reward_std" in random_rows:
        for k, v in {
            "episodes hitting any demand charge": (random_rows.n_windows_paid > 0).mean(),
            "charge steps penalised": random_rows.chg_steps_paid.sum() / max(random_rows.chg_steps.sum(), 1),
            "discharge steps penalised": random_rows.dis_steps_paid.sum() / max(random_rows.dis_steps.sum(), 1),
            "mean per-step reward | charge steps": random_rows.mean_r_chg.mean(),
            "mean per-step reward | discharge steps": random_rows.mean_r_dis.mean(),
            "reward std (within episode, mean)": random_rows.reward_std.mean(),
            "worst single-step reward (mean over eps)": random_rows.reward_min.mean(),
            "worst single-step demand ZAR (mean)": random_rows.max_demand_zar.mean(),
        }.items():
            print(f"  {k:>42}: {v:,.3f}")

    # Part 4: oracle with and without charging
    from oracle_bound import solve_episode

    lp_rows = []
    for start in sample:
        window = slice(int(start), int(start) + n)
        from sacbess.env.microgrid_env import MicrogridEnv

        env = MicrogridEnv(CANONICAL, config, "test")
        _, info = env.reset(seed=10_000 + int(start), options={"start_idx": int(start)})
        soc0 = info["soc"]
        del env
        full = solve_episode(
            net[window], tariff[window], float(month_peak_kw[int(start)]), soc0, config, start_idx=int(start)
        )
        never_charge = solve_episode(
            net[window],
            tariff[window],
            float(month_peak_kw[int(start)]),
            soc0,
            config,
            allow_charge=False,
            start_idx=int(start),
        )
        if full is None or never_charge is None:
            continue
        lp_rows.append(
            {
                "start": int(start),
                "idle": idle_map[int(start)],
                "oracle": full["oracle_cost"],
                "never_charge": never_charge["oracle_cost"],
            }
        )
    lp_results = pd.DataFrame(lp_rows)
    lp_results["oracle_sav"] = (lp_results.idle - lp_results.oracle) / lp_results.idle
    lp_results["nochg_sav"] = (lp_results.idle - lp_results.never_charge) / lp_results.idle
    print("\n== Part 4: value of charging at all (LP, perfect foresight, matched SoC) ==")
    print(
        f"  never-charge savings: mean {lp_results.nochg_sav.mean() * 100:.1f}%  median {lp_results.nochg_sav.median() * 100:.1f}%"
    )
    print(
        f"  full-oracle savings:  mean {lp_results.oracle_sav.mean() * 100:.1f}%  median {lp_results.oracle_sav.median() * 100:.1f}%"
    )
    print(
        f"  => fraction of oracle value requiring charge actions: "
        f"{(1 - lp_results.nochg_sav.mean() / lp_results.oracle_sav.mean()) * 100:.0f}%"
    )

    rollouts.to_csv(args.out, index=False)
    lp_results.to_csv(args.out.with_name("reward_audit_lp.csv"), index=False)
    print(f"\nwrote {args.out} and {args.out.with_name('reward_audit_lp.csv')}")


if __name__ == "__main__":
    main()

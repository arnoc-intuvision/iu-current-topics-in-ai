"""Upper bound on savings: optimal dispatch with perfect foresight, solved as a linear program.

Minimises energy cost plus demand charge for each test week, subject to the power balance,
battery limits and 30-minute demand windows of the environment. Compared with idle and B0.

Usage: python scripts/analysis/oracle_bound.py --workers 8
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"


def solve_episode(
    net_kw,
    rate,
    initial_peak_kw,
    initial_soc,
    cfg,
    allow_charge: bool = True,
    start_idx: int = 0,
    return_actions: bool = False,
    min_final_soc: float | None = None,
) -> dict | None:
    """Solve the dispatch LP for one window.

    allow_charge=False gives the bound for policies that never charge.
    start_idx aligns the 30-minute windows with the environment.
    min_final_soc sets a lower limit on the final state of charge.
    return_actions=True adds the power schedule (positive = charge).
    """
    n = len(net_kw)
    dt = cfg.dt_h
    capacity = cfg.battery.capacity_kwh
    max_power = cfg.battery.max_power_kw
    eta = cfg.battery.one_way_efficiency
    soc_min = capacity * cfg.battery.min_soc
    soc_max = capacity * cfg.battery.max_soc
    demand_rate = cfg.demand_charge_rate_zar_per_kw

    # Column index of each variable at step t
    charge_at = lambda t: t
    discharge_at = lambda t: n + t
    import_at = lambda t: 2 * n + t
    export_at = lambda t: 3 * n + t
    soc_at = lambda t: 4 * n + t
    peak_col = 5 * n + 1
    n_vars = 5 * n + 2

    # Steps that share a 30-min demand window
    pairs = []
    t = 0
    while t < n:
        if (t + start_idx) % 2 == 0:
            if t + 1 < n:
                pairs.append((t, t + 1))
            t += 2
        else:
            pairs.append((t, None))
            t += 1

    rows, cols, coefs, eq_rhs = [], [], [], []
    row = 0
    for t in range(n):  # import - export - charge + discharge = load - PV
        rows += [row, row, row, row]
        cols += [import_at(t), export_at(t), charge_at(t), discharge_at(t)]
        coefs += [1.0, -1.0, -1.0, 1.0]
        eq_rhs.append(net_kw[t])
        row += 1
    for t in range(n):  # state-of-charge balance
        rows += [row, row, row, row]
        cols += [soc_at(t + 1), soc_at(t), charge_at(t), discharge_at(t)]
        coefs += [1.0, -1.0, -dt * eta, dt / eta]
        eq_rhs.append(0.0)
        row += 1
    eq_matrix = coo_matrix((coefs, (rows, cols)), shape=(row, n_vars))
    eq_rhs = np.array(eq_rhs)

    rows, cols, coefs, ub_rhs = [], [], [], []
    row = 0
    for t in range(n):
        rows += [row, row]
        cols += [charge_at(t), soc_at(t)]
        coefs += [dt * eta, 1.0]
        ub_rhs.append(soc_max)  # charge limited by the SoC ceiling
        row += 1
        rows += [row, row]
        cols += [discharge_at(t), soc_at(t)]
        coefs += [dt / eta, -1.0]
        ub_rhs.append(-soc_min)  # discharge limited by the reserve
        row += 1
    for t1, t2 in pairs:
        if t2 is None:
            rows.append(row)
            cols.append(import_at(t1))
            coefs.append(0.5)
        else:
            rows += [row, row]
            cols += [import_at(t1), import_at(t2)]
            coefs += [0.5, 0.5]
        rows.append(row)
        cols.append(peak_col)
        coefs.append(-1.0)
        ub_rhs.append(0.0)  # window import <= peak
        row += 1
    rows.append(row)
    cols.append(peak_col)
    coefs.append(-1.0)
    ub_rhs.append(-initial_peak_kw)  # peak >= month-to-date peak
    row += 1
    ub_matrix = coo_matrix((coefs, (rows, cols)), shape=(row, n_vars))
    ub_rhs = np.array(ub_rhs)

    cost_vector = np.zeros(n_vars)
    cost_vector[2 * n : 3 * n] = rate * dt
    cost_vector[peak_col] = demand_rate

    bounds = [(0, max_power if allow_charge else 0)] * n + [(0, max_power)] * n + [(0, None)] * n + [(0, None)] * n
    bounds += [(soc_min, soc_max)] * (n + 1) + [(0, None)]
    bounds[soc_at(0)] = (initial_soc * capacity, initial_soc * capacity)
    if min_final_soc is not None:
        bounds[soc_at(n)] = (min_final_soc * capacity, soc_max)

    solution = linprog(
        cost_vector, A_ub=ub_matrix, b_ub=ub_rhs, A_eq=eq_matrix, b_eq=eq_rhs, bounds=bounds, method="highs"
    )
    if not solution.success:
        return None
    import_kw = solution.x[2 * n : 3 * n]
    charge_kw = solution.x[:n]
    discharge_kw = solution.x[n : 2 * n]
    energy = float(import_kw @ rate * dt)
    peak = solution.x[peak_col]
    demand = demand_rate * max(0.0, peak - initial_peak_kw)
    surplus_charged = float(np.minimum(charge_kw, np.maximum(-net_kw, 0.0)).sum() * dt)
    return {
        "oracle_cost": energy + demand,
        "oracle_energy": energy,
        "oracle_demand": demand,
        "oracle_peak_kw": float(peak),
        "charged_kwh": float(charge_kw.sum() * dt),
        "discharged_kwh": float(discharge_kw.sum() * dt),
        "surplus_charged_kwh": surplus_charged,
        "final_soc": float(solution.x[soc_at(n)] / capacity),
        **({"actions_kw": (charge_kw - discharge_kw).tolist()} if return_actions else {}),
    }


def run_policy(canonical, config, start, seed, kind) -> dict:
    """Cost of the idle or B0 policy for one week."""
    from sacbess.env.baselines import B0Policy
    from sacbess.env.microgrid_env import MicrogridEnv

    env = MicrogridEnv(canonical, config, "test")
    obs, info = env.reset(seed=seed, options={"start_idx": int(start)})
    soc0 = info["soc"]
    b0 = B0Policy(config.battery.max_power_kw)
    discharge_steps, charge_steps = 0, 0
    for _ in range(config.episode_steps):
        if kind == "idle":
            action = np.zeros(1)
        else:
            action = b0.action(env)
        obs, _, terminated, truncated, info = env.step(action)
        if info["action_raw"] > 0:
            discharge_steps += 1
        elif info["action_raw"] < 0:
            charge_steps += 1
    return {
        f"{kind}_cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
        f"{kind}_energy": info["episode_energy_cost_zar"],
        f"{kind}_demand": info["episode_demand_charge_zar"],
        f"{kind}_soc0": soc0,
        f"{kind}_dis_steps": discharge_steps,
        f"{kind}_chg_steps": charge_steps,
    }


def evaluate_start(args) -> dict:
    """Compare idle, B0 and the oracle on one week."""
    start, seed, with_soc_brackets = args
    import yaml as _yaml

    from sacbess.env.microgrid_env import MicrogridEnv

    with open(CONFIG) as f:
        config = _yaml.safe_load(f)
    from sacbess.env.config import EnvConfig

    config = EnvConfig.from_dict(config)
    canonical_df = pd.read_parquet(CANONICAL)
    n = config.episode_steps
    window = slice(start, start + n)
    net_kw = (canonical_df["load_kw_true"] - canonical_df["pv_kw_true"]).to_numpy()[window]
    rate = canonical_df["tariff_zar_kwh"].to_numpy()[window]
    initial_peak_kw = float(canonical_df["month_to_date_peak_kw"].to_numpy()[start])

    # Same initial SoC as the environment draws for this seed
    env = MicrogridEnv(CANONICAL, config, "test")
    _, info = env.reset(seed=seed, options={"start_idx": int(start)})
    soc_matched = info["soc"]
    del env

    row = {
        "start": int(start),
        "month": str(canonical_df.index[start].to_period("M")),
        "mtd0_kw": initial_peak_kw,
        "soc0_matched": soc_matched,
    }
    row.update(run_policy(CANONICAL, config, start, seed, "idle"))
    row.update(run_policy(CANONICAL, config, start, seed, "b0"))

    for tag, initial_soc in [("oracle", soc_matched)] + (
        [("oracle_soc04", 0.4), ("oracle_soc10", 1.0)] if with_soc_brackets else []
    ):
        solution = solve_episode(net_kw, rate, initial_peak_kw, initial_soc, config, start_idx=int(start))
        if solution is None:
            return {"start": int(start), "status": "lp_fail"}
        row.update(
            {
                key if key == "final_soc" else f"{tag}_{key.replace('oracle_', '')}": value
                for key, value in solution.items()
            }
        )
    row["status"] = "ok"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", type=int, default=904)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "protocol" / "oracle.csv")
    args = parser.parse_args()

    starts = pd.read_parquet(CANONICAL.parent / "episode_starts.parquet")
    test_starts = starts.loc[starts["split"] == "test", "start_idx"].to_numpy()
    if args.starts < len(test_starts):
        rng = np.random.default_rng(0)
        test_starts = np.sort(rng.choice(test_starts, size=args.starts, replace=False))
    jobs = [(int(start), 10_000 + int(start), True) for start in test_starts]

    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(evaluate_start, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}")

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ok.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(ok)} episodes)")

    idle = ok["idle_cost"]
    for column, label in [
        ("b0_cost", "B0"),
        ("oracle_cost", "oracle(matched SoC)"),
        ("oracle_soc04_cost", "oracle SoC0=0.4"),
        ("oracle_soc10_cost", "oracle SoC0=1.0"),
    ]:
        if column in ok:
            savings = (idle - ok[column]) / idle
            print(
                f"{label:>22}: cost IQM {ok[column].mean():>10,.0f}  savings mean {savings.mean() * 100:5.1f}%  "
                f"IQM {savings.quantile(0.75) * 0 + savings.median() * 100:5.1f}%  min {savings.min() * 100:6.1f}%  "
                f"p90 {savings.quantile(0.9) * 100:5.1f}%"
            )
    print("\nby month (mean savings vs idle):")
    monthly = ok.assign(
        b0_sav=(idle - ok.b0_cost) / idle,
        oracle_sav=(idle - ok.oracle_cost) / idle,
        idle_demand=ok.idle_demand,
        oracle_demand=ok.oracle_demand,
    )
    print(monthly.groupby("month")[["b0_sav", "oracle_sav", "idle_demand", "oracle_demand"]].mean().round(3))


if __name__ == "__main__":
    main()

"""Evaluate extra SAC models on all 22 fault conditions and compare them with the study arms.

Usage: python scripts/analysis/eval_arm.py --dir runs/probe_s12 --label S1.2 --compare S1 S0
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

CANONICAL = ROOT / "data" / "processed" / "canonical.parquet"
CONFIG = ROOT / "configs" / "env.yaml"
CONDITIONS = [("none", 0)] + [(f, s) for f in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"] for s in [1, 2, 3]]


def eval_model(
    model_path: str,
    label: str,
    episodes: int,
    eval_seed: int,
    split: str = "test",
    reliability: str | None = None,
    head_path: str | None = None,
) -> list[dict]:
    """Run one model through all 22 fault conditions."""
    from stable_baselines3 import SAC

    from sacbess.env.config import EnvConfig
    from sacbess.factory import build_env
    from sacbess.env.microgrid_env import MicrogridEnv

    with open(CONFIG) as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    model = SAC.load(model_path, device="cpu")
    import re

    seed = int(re.search(r"seed(\d+)", str(model_path)).group(1))

    test_env = MicrogridEnv(CANONICAL, config, split)
    max_power_kw = config.battery.max_power_kw
    rng = np.random.default_rng(eval_seed)
    starts = rng.choice(test_env.valid_starts[split], size=episodes, replace=True)
    seeds = [eval_seed + 1000 + i for i in range(episodes)]
    del test_env

    def run_episode(fault, severity, start, episode_seed):
        env = build_env(
            CANONICAL,
            config,
            split,
            fault=(None if fault in (None, "none") else fault),
            severity=severity,
            reliability=reliability,
            head_path=head_path,
            dispatch_features=True,
        )
        obs, info = env.reset(seed=episode_seed, options={"start_idx": int(start)})
        actions, steps, clipped, saturated = [], 0, 0, 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            actions.append(float(np.asarray(action).reshape(-1)[0]))
            steps += 1
            clipped += int(info["clipped"])
            saturated += int(abs(info["action_raw"]) >= 0.99)
            done = terminated or truncated
        return {
            "cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
            "energy": info["episode_energy_cost_zar"],
            "demand": info["episode_demand_charge_zar"],
            "clipped": clipped / max(steps, 1),
            "sat": saturated / max(steps, 1),
            "actions": np.array(actions),
        }

    clean_actions = None
    rows = []
    for fault, severity in CONDITIONS:
        episode_actions = []
        for start, episode_seed in zip(starts, seeds):
            result = run_episode(fault, severity, start, episode_seed)
            episode_actions.append(result.pop("actions"))
            rows.append({"arm": label, "seed": seed, "fault": fault, "severity": severity, **result})
        if fault == "none":
            clean_actions = episode_actions
        else:
            deviation = float(
                np.mean([np.abs(action - clean).mean() for action, clean in zip(episode_actions, clean_actions)])
            )
            for row in rows[-len(episode_actions) :]:
                row["act_dev"] = deviation
    for row in rows:
        row.setdefault("act_dev", 0.0)
    return rows


def iqm(values):
    """Interquartile mean."""
    values = np.sort(np.asarray(values))
    first, last = int(np.ceil(len(values) * 0.25)), int(np.ceil(len(values) * 0.75))
    return float(values[first:last].mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=4242)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare", nargs="*", default=["S1", "S0"])
    args = parser.parse_args()

    models = sorted(args.dir.glob(f"sac_{args.label}_seed*.zip"))
    assert models, f"no models matching sac_{args.label}_seed*.zip in {args.dir}"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(eval_model, str(model_path), args.label, args.episodes, args.eval_seed) for model_path in models
        ]
        rows = [row for future in futures for row in future.result()]
    df = pd.DataFrame(rows)
    results = args.dir / f"results_{args.label}.parquet"
    df.to_parquet(results, index=False)
    print(f"wrote {results} ({len(df)} rows)\n")

    protocol = pd.read_parquet(ROOT / "runs" / "protocol" / "results.parquet")
    new_costs = df.groupby(["arm", "seed", "fault", "severity"]).agg(cost=("cost", "mean")).reset_index()
    protocol_costs = protocol.groupby(["arm", "seed", "fault", "severity"]).agg(cost=("cost", "mean")).reset_index()
    costs = pd.concat([new_costs, protocol_costs], ignore_index=True)

    def retained(arm):
        """Retained performance per condition and mean clean cost of one arm."""
        arm_rows = costs[costs.arm == arm]
        clean_cost = arm_rows[arm_rows.fault == "none"].set_index("seed")["cost"]
        results = {}
        for fault, severity in CONDITIONS[1:]:
            corrupted_cost = arm_rows[(arm_rows.fault == fault) & (arm_rows.severity == severity)].set_index("seed")[
                "cost"
            ]
            results[(fault, severity)] = (clean_cost / corrupted_cost).reindex(corrupted_cost.index).dropna()
        return results, float(clean_cost.mean())

    retained_by_arm = {}
    clean_means = {}
    for arm in [args.label] + args.compare:
        retained_by_arm[arm], clean_means[arm] = retained(arm)

    print(f"clean mean cost: " + "  ".join(f"{other}={clean_means[other]:,.0f}" for other in retained_by_arm))
    print("\nretained performance (IQM) and paired diffs vs " + ", ".join(args.compare) + ":")
    rng = np.random.default_rng(0)
    print(
        f"{'cond':>6} "
        + " ".join(f"{other:>7}" for other in retained_by_arm)
        + "   "
        + " ".join(f"{args.label}-{other}: d [CI]{'':4}" for other in args.compare)
    )
    for fault, severity in CONDITIONS[1:]:
        cells = []
        for arm in retained_by_arm:
            cells.append(f"{iqm(retained_by_arm[arm][(fault, severity)]):7.3f}")
        diffs = []
        for other in args.compare:
            difference = (
                retained_by_arm[args.label][(fault, severity)] - retained_by_arm[other][(fault, severity)]
            ).dropna()
            boot_means = [difference[rng.choice(len(difference), len(difference))].mean() for _ in range(2000)]
            ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
            marker = "*" if ci_low > 0 else ("v" if ci_high < 0 else " ")
            diffs.append(f"{difference.mean():+.3f} [{ci_low:+.3f},{ci_high:+.3f}]{marker}")
        print(f"{fault + str(severity):>6} " + " ".join(cells) + "   " + "   ".join(diffs))
    print("\n(* = new arm significantly better, v = significantly worse, blank = overlap)")


if __name__ == "__main__":
    main()

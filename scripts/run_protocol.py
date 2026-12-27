"""Main study: train, evaluate and analyse the four arms (S0-S3) over 10 seeds.

Usage:
  python scripts/run_protocol.py train --steps 300000 --seeds 10 --workers 8
  python scripts/run_protocol.py eval --seeds 10 --workers 4
  python scripts/run_protocol.py analyze
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARMS = ["S0", "S1", "S2", "S3"]
PYTHON = sys.executable
RUNS_DIR = ROOT / "runs" / "protocol"
CONDITIONS = [("none", 0)] + [(f, s) for f in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"] for s in [1, 2, 3]]


def cmd_train(args) -> None:
    """Train every missing arm/seed combination in parallel."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    head_path = RUNS_DIR / "reliability_head.pt"
    if not head_path.exists():
        print("pretraining S3 reliability head...")
        subprocess.run([PYTHON, str(ROOT / "scripts" / "train_head.py"), "--out", str(head_path)], check=True)
    jobs = []
    for arm in ARMS:
        for seed in range(args.seeds):
            model_path = RUNS_DIR / f"sac_{arm}_seed{seed}.zip"
            if model_path.exists():
                print(f"skip {model_path.name} (exists)")
                continue
            jobs.append((arm, seed))
    running: list[tuple[subprocess.Popen, str]] = []
    started_at = time.time()
    next_job = 0
    while next_job < len(jobs) or running:
        while next_job < len(jobs) and len(running) < args.workers:
            arm, seed = jobs[next_job]
            log = open(RUNS_DIR / f"train_{arm}_seed{seed}.log", "w")  # noqa: SIM115
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            process = subprocess.Popen(
                [
                    PYTHON,
                    str(ROOT / "scripts" / "train_sac.py"),
                    "--arm",
                    arm,
                    "--seed",
                    str(seed),
                    "--steps",
                    str(args.steps),
                    "--out",
                    str(RUNS_DIR),
                    "--head",
                    str(head_path),
                    "--dispatch-features",
                    "--demo-steps",
                    str(args.demo_steps),
                    "--demo-decay",
                    str(args.demo_decay),
                    "--hidden",
                    args.hidden,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            running.append((process, f"{arm}_seed{seed}"))
            print(f"[{next_job + 1}/{len(jobs)}] launched {arm} seed {seed}")
            next_job += 1
        still_running = []
        for process, tag in running:
            if process.poll() is None:
                still_running.append((process, tag))
            else:
                print(f"done {tag} (rc={process.returncode}, elapsed {time.time() - started_at:.0f}s)")
        running = still_running
        time.sleep(2)
    print(f"training phase complete in {time.time() - started_at:.0f}s ({len(jobs)} runs)")


def _eval_model(arm: str, seed: int, episodes: int, eval_seed: int) -> list[dict]:
    """Run one trained model through all 22 fault conditions on the same episodes."""
    import numpy as np
    import yaml

    from sacbess.env.config import EnvConfig
    from sacbess.factory import build_env

    with open(ROOT / "configs" / "env.yaml") as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    canonical = ROOT / "data" / "processed" / "canonical.parquet"
    from stable_baselines3 import SAC

    model = SAC.load(RUNS_DIR / f"sac_{arm}_seed{seed}.zip", device="cpu")
    reliability = {"S2": "S2", "S3": "S3"}.get(arm)
    head_path = str(RUNS_DIR / "reliability_head.pt") if arm == "S3" else None

    from sacbess.env.microgrid_env import MicrogridEnv

    test_env = MicrogridEnv(canonical, config, "test")
    max_power_kw = config.battery.max_power_kw
    soc_min = config.battery.min_soc
    soc_max = config.battery.max_soc
    rng = np.random.default_rng(eval_seed)
    starts = rng.choice(test_env.valid_starts["test"], size=episodes, replace=True)
    seeds = [eval_seed + 1000 + i for i in range(episodes)]
    del test_env

    def run_episode(fault, severity, start, episode_seed):
        env = build_env(
            canonical,
            config,
            "test",
            fault=(None if fault in (None, "none") else fault),
            severity=severity,
            reliability=reliability,
            head_path=head_path,
            dispatch_features=True,
        )
        obs, info = env.reset(seed=episode_seed, options={"start_idx": int(start)})
        actions, steps = [], 0
        clip_any = clip_discharge = clip_charge = clip_floor = clip_ceil = clip_full = saturated = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            actions.append(float(np.asarray(action).reshape(-1)[0]))
            steps += 1
            desired_kw, applied_kw = info["action_desired_kw"], info["action_applied_kw"]
            if info["clipped"]:
                clip_any += 1
                if desired_kw > 0:
                    clip_discharge += 1
                    if info["soc"] <= soc_min + 1e-9:
                        clip_floor += 1
                else:
                    clip_charge += 1
                    if info["soc"] >= soc_max - 1e-9:
                        clip_ceil += 1
                if abs(desired_kw) >= max_power_kw - 0.5:
                    clip_full += 1
            if abs(info["action_raw"]) >= 0.99:
                saturated += 1
            done = terminated or truncated
        n_steps = max(steps, 1)
        return {
            "cost": info["episode_energy_cost_zar"] + info["episode_demand_charge_zar"],
            "energy": info["episode_energy_cost_zar"],
            "demand": info["episode_demand_charge_zar"],
            "clipped": clip_any / n_steps,
            "clip_dis": clip_discharge / n_steps,
            "clip_chg": clip_charge / n_steps,
            "clip_floor": clip_floor / n_steps,
            "clip_ceil": clip_ceil / n_steps,
            "clip_full": clip_full / n_steps,
            "sat": saturated / n_steps,
            "actions": np.array(actions),
        }

    clean_actions = None
    rows = []
    for fault, severity in CONDITIONS:
        episode_actions = []
        for start, episode_seed in zip(starts, seeds):
            result = run_episode(fault, severity, start, episode_seed)
            episode_actions.append(result.pop("actions"))
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "fault": fault,
                    "severity": severity,
                    "start": int(start),
                    **result,
                }
            )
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


def cmd_eval(args) -> None:
    """Evaluate all trained models and write results.parquet."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        (arm, seed) for arm in ARMS for seed in range(args.seeds) if (RUNS_DIR / f"sac_{arm}_seed{seed}.zip").exists()
    ]
    all_rows = []
    started_at = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_eval_model, arm_done, seed_done, args.episodes, args.eval_seed): (arm_done, seed_done)
            for arm_done, seed_done in tasks
        }
        for n_done, future in enumerate(as_completed(futures), start=1):
            rows = future.result()
            all_rows.extend(rows)
            arm_done, seed_done = futures[future]
            print(f"evaluated {arm_done} seed {seed_done} ({n_done}/{len(tasks)}, {time.time() - started_at:.0f}s)")
    import pandas as pd

    out_path = RUNS_DIR / "results.parquet"
    pd.DataFrame(all_rows).to_parquet(out_path, index=False)
    print(f"wrote {out_path} ({len(all_rows)} rows)")


def iqm(values: np.ndarray) -> float:
    """Interquartile mean."""
    ordered = np.sort(np.asarray(values, dtype=float))
    n = len(ordered)
    first = int(np.ceil(n * 0.25))
    last = int(np.ceil(n * 0.75))
    return float(np.mean(ordered[first:last])) if last > first else float(np.mean(ordered))


def compare_to_s1(fault, severity, arm, n_seeds, retained):
    """Label whether an arm retains more performance than S1 (95% interval)."""
    arm_retained = retained.get((arm, fault, severity))
    s1_retained = retained.get(("S1", fault, severity))
    if arm_retained is None or s1_retained is None or len(arm_retained) < n_seeds or len(s1_retained) < n_seeds:
        return "  --  "
    difference = arm_retained - s1_retained
    ci_low, ci_high = np.percentile(difference, [2.5, 97.5])
    return "  yes  " if ci_low > 0 else ("  no   " if ci_high < 0 else " overlap")


def cmd_analyze(args) -> None:
    """Compute retained performance (clean cost / corrupted cost) with bootstrap intervals."""
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(RUNS_DIR / "results.parquet")
    per_seed = (
        df.groupby(["arm", "seed", "fault", "severity"])
        .agg(
            cost=("cost", "mean"),
            energy=("energy", "mean"),
            demand=("demand", "mean"),
            clipped=("clipped", "mean"),
            act_dev=("act_dev", "mean"),
            clip_dis=("clip_dis", "mean"),
            clip_chg=("clip_chg", "mean"),
            clip_floor=("clip_floor", "mean"),
            clip_ceil=("clip_ceil", "mean"),
            clip_full=("clip_full", "mean"),
            sat=("sat", "mean"),
        )
        .reset_index()
    )

    print("\n=== Clean-data cost (price of robustness anchor), ZAR/week ===")
    for arm in ARMS:
        cost = per_seed[(per_seed.arm == arm) & (per_seed.fault == "none")]["cost"].to_numpy()
        print(
            f"  {arm}: IQM {iqm(cost):,.0f}  [{np.percentile(cost, 2.5):,.0f}, {np.percentile(cost, 97.5):,.0f}] (n={len(cost)})"
        )

    retained = {}
    for arm in ARMS:
        arm_rows = per_seed[per_seed.arm == arm]
        clean_cost = arm_rows[arm_rows.fault == "none"].set_index("seed")["cost"]
        for fault, severity in CONDITIONS[1:]:
            corrupted_cost = arm_rows[(arm_rows.fault == fault) & (arm_rows.severity == severity)].set_index("seed")[
                "cost"
            ]
            retained[(arm, fault, severity)] = (
                (clean_cost / corrupted_cost).reindex(corrupted_cost.index).dropna().to_numpy()
            )

    rng = np.random.default_rng(0)
    n_boot = 5000
    n_seeds = args.seeds
    seeds_idx = np.arange(n_seeds)
    boot_iqm = {key: np.empty(n_boot) for key in retained}
    for draw in range(n_boot):
        resample = rng.choice(seeds_idx, size=n_seeds, replace=True)
        for key, values in retained.items():
            if len(values) == n_seeds:
                boot_iqm[key][draw] = iqm(values[resample])

    print("\n=== Retained performance (IQM [2.5%, 97.5% bootstrap CI], clean/corrupted cost) ===")
    header = f"{'cond':>8} | " + " | ".join(f"{a:>24}" for a in ARMS) + " | S2-S1 sig | S3-S1 sig"
    print(header)
    print("-" * len(header))
    for fault, severity in CONDITIONS[1:]:
        cells = []
        for arm in ARMS:
            values = retained.get((arm, fault, severity), np.array([]))
            if len(values) != n_seeds:
                cells.append(f"{'--':>24}")
                continue
            boot_values = boot_iqm[(arm, fault, severity)]
            cells.append(
                f"{iqm(values):.3f} [{np.percentile(boot_values, 2.5):.3f},{np.percentile(boot_values, 97.5):.3f}]"
            )
        print(
            f"{fault + str(severity):>8} | "
            + " | ".join(cells)
            + f" | {compare_to_s1(fault, severity, 'S2', n_seeds, retained)}"
            f" | {compare_to_s1(fault, severity, 'S3', n_seeds, retained)}"
        )

    print("\n=== Companions (arm means across seeds): clip decomposition, action deviation ===")
    print("    clipped = any curtailment of the requested power;")
    print("    floor/ceil = discharge cut at the reserve floor / charge cut at the SoC ceiling;")
    print("    full-req = curtailed while requesting the full inverter rating; sat = |a| >= 0.99")
    for arm in ARMS:
        arm_rows = per_seed[(per_seed.arm == arm) & ((per_seed.severity == 3) | (per_seed.fault == "none"))]
        for fault in ["none", "F1", "F2", "F6a"]:
            selected = arm_rows[(arm_rows.fault == fault) & (arm_rows.severity == (3 if fault != "none" else 0))]
            if len(selected):
                print(
                    f"  {arm} {fault:>4}: clipped {selected.clipped.mean() * 100:5.1f}% "
                    f"(floor {selected.clip_floor.mean() * 100:5.1f} | ceil {selected.clip_ceil.mean() * 100:4.1f} | "
                    f"full-req {selected.clip_full.mean() * 100:4.1f})  sat {selected.sat.mean() * 100:4.1f}%  "
                    f"act_dev {selected.act_dev.mean():.3f}"
                )

    retained_path = RUNS_DIR / "analysis_retained.csv"
    rows = [
        {
            "arm": a,
            "fault": f,
            "severity": s,
            "iqm": iqm(retained[(a, f, s)]),
            "ci_lo": np.percentile(boot_iqm[(a, f, s)], 2.5),
            "ci_hi": np.percentile(boot_iqm[(a, f, s)], 97.5),
        }
        for (a, f, s) in retained
        if len(retained[(a, f, s)]) == n_seeds
    ]
    pd.DataFrame(rows).to_csv(retained_path, index=False)
    print(f"\nwrote {retained_path}")

    companions = (
        per_seed.groupby(["arm", "fault", "severity"])
        .agg(
            cost=("cost", "mean"),
            energy=("energy", "mean"),
            demand=("demand", "mean"),
            clipped=("clipped", "mean"),
            clip_dis=("clip_dis", "mean"),
            clip_chg=("clip_chg", "mean"),
            clip_floor=("clip_floor", "mean"),
            clip_ceil=("clip_ceil", "mean"),
            clip_full=("clip_full", "mean"),
            sat=("sat", "mean"),
            act_dev=("act_dev", "mean"),
        )
        .reset_index()
    )
    companions_path = RUNS_DIR / "analysis_companions.csv"
    companions.to_csv(companions_path, index=False)
    print(f"wrote {companions_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    phases = parser.add_subparsers(dest="phase", required=True)
    train_parser = phases.add_parser("train")
    train_parser.add_argument("--steps", type=int, default=300_000)
    train_parser.add_argument("--seeds", type=int, default=10)
    train_parser.add_argument("--workers", type=int, default=8)
    train_parser.add_argument("--demo-steps", type=int, default=30_000)
    train_parser.add_argument("--demo-decay", type=int, default=100_000)
    train_parser.add_argument("--hidden", default="1024,1024")
    eval_parser = phases.add_parser("eval")
    eval_parser.add_argument("--seeds", type=int, default=10)
    eval_parser.add_argument("--episodes", type=int, default=2)
    eval_parser.add_argument("--workers", type=int, default=4)
    eval_parser.add_argument("--eval-seed", type=int, default=4242)
    analyze_parser = phases.add_parser("analyze")
    analyze_parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "analyze": cmd_analyze}[args.phase](args)


if __name__ == "__main__":
    main()

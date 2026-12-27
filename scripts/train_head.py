"""Train the S3 reliability head on corrupted training episodes (faults F1-F4 only).

Usage: python scripts/train_head.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--canonical", type=Path, default=ROOT / "data" / "processed" / "canonical.parquet")
    parser.add_argument("--env-config", type=Path, default=ROOT / "configs" / "env.yaml")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "protocol" / "reliability_head.pt")
    args = parser.parse_args()

    import numpy as np
    import yaml

    from sacbess.corruption.wrapper import CorruptionWrapper
    from sacbess.data.splits import build_splits, row_split_mask
    from sacbess.env.config import EnvConfig
    from sacbess.env.microgrid_env import MicrogridEnv
    from sacbess.reliability.features import N_SENSOR, ReliabilityFeatures, SitePriors
    from sacbess.reliability.learned_head import train_head

    with open(args.env_config) as x:
        config = EnvConfig.from_dict(yaml.safe_load(x))

    core = MicrogridEnv(args.canonical, config, "train")
    weeks = build_splits(core.frame, embargo_steps=96, seed=0)
    train_mask = row_split_mask(core.frame, weeks, "train")
    priors = SitePriors.fit(core.frame, train_mask)
    starts = core.valid_starts["train"]

    rng = np.random.default_rng(args.seed)
    selected = rng.choice(len(starts), size=min(args.episodes, len(starts)), replace=False)
    feats_all, mask_all = [], []
    n_fault_episodes = 0
    for n, start_row in enumerate(selected):
        fault = "MIX_TRAIN" if rng.random() < 0.6 else "none"
        import gymnasium

        env = gymnasium.wrappers.TimeLimit(
            CorruptionWrapper(
                MicrogridEnv(args.canonical, config, "train"),
                fault=fault,
                severity=0,
            ),
            max_episode_steps=config.episode_steps,
        )
        start = int(starts[start_row])
        seed = int(rng.integers(1 << 31))
        obs, info = env.reset(seed=seed, options={"start_idx": start})
        stream = ReliabilityFeatures(priors)
        stream.reset()
        episode_feats, episode_masks = [], []
        done = False
        while not done:
            x, _ = stream.step(obs, info["obs_pos"])
            mask = info["corruption_mask"][:N_SENSOR]
            episode_feats.append(x)
            episode_masks.append(mask)
            obs, _, terminated, truncated, info = env.step(np.zeros(1))
            done = terminated or truncated
        feats_all.append(np.stack(episode_feats))
        mask_all.append(np.stack(episode_masks))
        if fault != "none":
            n_fault_episodes += 1
        print(
            f"episode {n + 1}/{len(selected)}: fault={fault} resolved={info['fault']}/s{info['severity']} mask_rate={np.stack(episode_masks).mean():.3f}"
        )

    feats = np.stack(feats_all)
    masks = np.stack(mask_all).astype(np.float32)
    stats = train_head(feats, masks, args.out, epochs=args.epochs, seed=args.seed, hidden=args.hidden)
    print(f"head trained: {stats} | fault episodes: {n_fault_episodes}/{len(selected)}")


if __name__ == "__main__":
    main()

"""Fault detection accuracy of the rule, MLP head and CNN head per fault and severity.

Usage: python scripts/analysis/head_benchmark.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import yaml


def collect(config, priors, canonical, fault, severity, n_episodes, starts, seed, split="train"):
    """Return features (N, T, 8, 6) and masks (N, T, 8) for one fault condition."""
    import gymnasium

    from sacbess.corruption.wrapper import CorruptionWrapper
    from sacbess.env.microgrid_env import MicrogridEnv
    from sacbess.reliability.features import N_SENSOR, ReliabilityFeatures

    rng = np.random.default_rng(seed)
    selected = rng.choice(len(starts), size=min(n_episodes, len(starts)), replace=False)
    feats_all, mask_all = [], []
    for i in selected:
        env = gymnasium.wrappers.TimeLimit(
            CorruptionWrapper(
                MicrogridEnv(canonical, config, split),
                fault=fault if fault != "none" else "none",
                severity=severity,
            ),
            max_episode_steps=config.episode_steps,
        )
        obs, info = env.reset(seed=int(rng.integers(1 << 31)), options={"start_idx": int(starts[i])})
        stream = ReliabilityFeatures(priors)
        stream.reset()
        episode_feats, episode_masks = [], []
        done = False
        while not done:
            x, _ = stream.step(obs, info["obs_pos"])
            episode_feats.append(x)
            episode_masks.append(info["corruption_mask"][:N_SENSOR])
            obs, _, terminated, truncated, info = env.step(np.zeros(1))
            done = terminated or truncated
        feats_all.append(np.stack(episode_feats))
        mask_all.append(np.stack(episode_masks))
    return np.stack(feats_all), np.stack(mask_all).astype(np.float32)


def auroc(labels, scores):
    """Rank-based AUROC with tie handling."""
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n_pos, n_neg = labels.sum(), (1 - labels).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    first = 0
    while first < len(sorted_scores):
        last = first
        while last + 1 < len(sorted_scores) and sorted_scores[last + 1] == sorted_scores[first]:
            last += 1
        ranks[order[first : last + 1]] = 0.5 * (first + last) + 1.0
        first = last + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def precision_recall(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=bool)
    flagged = np.asarray(scores) >= threshold
    true_pos = float((flagged & labels).sum())
    false_pos = float((flagged & ~labels).sum())
    false_neg = float((~flagged & labels).sum())
    precision = true_pos / (true_pos + false_pos) if true_pos + false_pos > 0 else float("nan")
    recall = true_pos / (true_pos + false_neg) if true_pos + false_neg > 0 else float("nan")
    return precision, recall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--eval-eps", type=int, default=2)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch

    from sacbess.data.splits import build_splits, row_split_mask
    from sacbess.env.config import EnvConfig
    from sacbess.env.microgrid_env import MicrogridEnv
    from sacbess.reliability.conv_head import FrozenConvHead, train_conv_head
    from sacbess.reliability.deterministic import rule_reliability
    from sacbess.reliability.features import SitePriors
    from sacbess.reliability.learned_head import build_head, train_head

    with open(ROOT / "configs" / "env.yaml") as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    canonical = ROOT / "data" / "processed" / "canonical.parquet"
    core = MicrogridEnv(canonical, config, "train")
    weeks = build_splits(core.frame, embargo_steps=96, seed=0)
    train_mask = row_split_mask(core.frame, weeks, "train")
    priors = SitePriors.fit(core.frame, train_mask)
    del core

    out_dir = ROOT / "runs" / "head_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Same training episodes for both heads
    print(f"collecting {args.episodes} training episodes (MIX_TRAIN mix)...")
    rng = np.random.default_rng(args.seed)
    train_env = MicrogridEnv(canonical, config, "train")
    starts = train_env.valid_starts["train"]
    del train_env
    feats_mix, masks_mix = collect(config, priors, canonical, "MIX_TRAIN", 0, args.episodes, starts, args.seed + 1)
    feats_clean, masks_clean = collect(
        config, priors, canonical, "none", 0, max(args.episodes // 2, 4), starts, args.seed + 2
    )
    feats_tr = np.concatenate([feats_mix, feats_clean])
    masks_tr = np.concatenate([masks_mix, np.zeros_like(masks_clean, dtype=np.float32)])
    print(f"train set: {len(feats_tr)} episodes, mask_rate {masks_tr.mean():.3f}")

    print("\ntraining pointwise MLP head (512)...")
    if not (out_dir / "mlp_head.pt").exists():
        mlp_stats = train_head(
            feats_tr, masks_tr, out_dir / "mlp_head.pt", epochs=args.epochs, seed=args.seed, hidden=512
        )
        print(f"  {mlp_stats}")
    else:
        print("  (reuse existing mlp_head.pt)")
    print(
        "training temporal CNN head (width %d, %s)..."
        % (args.width, "mps" if torch.backends.mps.is_available() else "cpu")
    )
    if not (out_dir / "conv_head.pt").exists():
        cnn_stats = train_conv_head(
            feats_tr, masks_tr, out_dir / "conv_head.pt", epochs=args.epochs, seed=args.seed, width=args.width
        )
        print(f"  {cnn_stats}")
    else:
        print("  (reuse existing conv_head.pt)")

    import torch as th

    class FrozenMLP:
        """Scores whole feature sequences with the trained MLP head."""

        def __init__(self, path):
            checkpoint = th.load(path, map_location="cpu")
            hidden = int(checkpoint.get("hidden", 512))
            self.head = build_head(hidden=hidden)
            self.head.load_state_dict(checkpoint["state_dict"])
            self.head.eval()
            self.ch = th.arange(8)

        def predict_corruption_prob(self, feats):
            from sacbess.reliability.features import FEAT_DIM

            with th.no_grad():
                f = th.tensor(feats.reshape(-1, FEAT_DIM), dtype=th.float32)
                c = th.tile(th.arange(8), (len(feats),))
                return th.sigmoid(self.head(f, c)).numpy().reshape(len(feats), 8)

    mlp = FrozenMLP(out_dir / "mlp_head.pt")
    cnn = FrozenConvHead(out_dir / "conv_head.pt")

    # Evaluate on validation episodes
    print(f"\nbenchmarking detection (eval episodes per condition: {args.eval_eps})...")
    val_starts = MicrogridEnv(canonical, config, "val").valid_starts["val"]
    header = f"{'cond':>6} {'mask%':>6} | {'rule':>22} | {'MLP':>22} | {'CNN':>22}"
    print(header)
    print(
        f"{'':>6} {'':>6} | {'AUROC':>7} {'P':>6} {'R':>6} | {'AUROC':>7} {'P':>6} {'R':>6} | {'AUROC':>7} {'P':>6} {'R':>6}"
    )
    print("-" * len(header))
    rows = []
    for fault, severity in [("none", 0)] + [
        (f, s) for f in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"] for s in [1, 2, 3]
    ]:
        feats_eval, masks_eval = collect(
            config,
            priors,
            canonical,
            fault if fault != "none" else "none",
            severity,
            args.eval_eps,
            val_starts,
            args.seed + 100 + severity * 10 + (ord(fault[0]) if fault != "none" else 0),
            split="val",
        )
        labels = masks_eval.reshape(-1)
        mask_pct = 100 * labels.mean()
        rule_scores = np.stack([rule_reliability(f) for f in feats_eval.reshape(-1, 8, 6)])
        p_rule = (1.0 - rule_scores).reshape(-1)
        p_mlp = mlp.predict_corruption_prob(feats_eval.reshape(-1, 8, 6)).reshape(-1)
        p_cnn = cnn.predict_corruption_prob(feats_eval.reshape(-1, 8, 6)).reshape(-1)
        cells = []
        for p in (p_rule, p_mlp, p_cnn):
            if fault == "none":
                cells.append((float("nan"), *precision_recall(labels, p, threshold=0.5)))
            else:
                cells.append((auroc(labels, p), *precision_recall(labels, p, threshold=0.5)))
        label = "clean" if fault == "none" else f"{fault}{severity}"
        print(f"{label:>6} {mask_pct:>5.1f}% | " + " | ".join(f"{a:>7.3f} {p:>6.3f} {r:>6.3f}" for a, p, r in cells))
        rows.append(
            {
                "cond": label,
                "mask_pct": mask_pct,
                "rule_auroc": cells[0][0],
                "rule_p": cells[0][1],
                "rule_r": cells[0][2],
                "mlp_auroc": cells[1][0],
                "mlp_p": cells[1][1],
                "mlp_r": cells[1][2],
                "cnn_auroc": cells[2][0],
                "cnn_p": cells[2][1],
                "cnn_r": cells[2][2],
            }
        )

    import pandas as pd

    out_csv = out_dir / "benchmark.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nwrote {out_csv}")
    print("clean row: P = false-positive rate (no true corruptions), AUROC n/a")


if __name__ == "__main__":
    main()

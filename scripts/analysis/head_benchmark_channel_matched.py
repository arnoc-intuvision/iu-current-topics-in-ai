"""Fault detection accuracy measured within each channel.

Pooling all channels rewards a detector that only learned which channels usually fail.
This script therefore reports pooled and per-channel AUROC side by side.

Usage:
  python scripts/analysis/head_benchmark_channel_matched.py
  HEAD_PATH=runs/protocol/reliability_head.pt EVAL_EPS=20 python scripts/analysis/head_benchmark_channel_matched.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _numpy_torch_load as ptload
import gymnasium

from sacbess.corruption.wrapper import CorruptionWrapper
from sacbess.data.splits import build_splits, row_split_mask
from sacbess.env.config import EnvConfig
from sacbess.env.microgrid_env import MicrogridEnv
from sacbess.reliability.deterministic import rule_reliability
from sacbess.reliability.features import N_SENSOR, ReliabilityFeatures, SitePriors

CHANNEL_NAMES = ["PM1", "PM0_A", "PM0_B", "IRR1", "IRR2", "IRR1_T", "IRR2_T", "SAT_GTI"]


class NumpyHead:
    """Numpy version of the MLP head, so torch is not needed."""

    def __init__(self, path):
        state = ptload.load(path)["state_dict"]
        self.E = state["embed.weight"]
        self.W = [state["net.0.weight"], state["net.2.weight"], state["net.4.weight"]]
        self.b = [state["net.0.bias"], state["net.2.bias"], state["net.4.bias"]]

    def p(self, feats):
        """Features (N, 8, 6) -> corruption probability (N, 8)."""
        n_samples = feats.shape[0]
        x = np.concatenate([feats.reshape(-1, feats.shape[-1]), np.tile(self.E, (n_samples, 1))], -1)
        hidden = np.maximum(x @ self.W[0].T + self.b[0], 0)
        hidden = np.maximum(hidden @ self.W[1].T + self.b[1], 0)
        logits = (hidden @ self.W[2].T + self.b[2]).ravel()
        return (1 / (1 + np.exp(-logits))).reshape(n_samples, N_SENSOR)


def auroc(labels, scores):
    """Rank-based AUROC with tie handling."""
    labels = np.asarray(labels, float)
    scores = np.asarray(scores, float)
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


THRESHOLD = 0.5  # on p(corrupted)


def recall(labels, scores, threshold=THRESHOLD):
    """Share of corrupted samples that are flagged."""
    labels = np.asarray(labels, bool)
    return float((np.asarray(scores)[labels] >= threshold).mean()) if labels.any() else float("nan")


def fpr(labels, scores, threshold=THRESHOLD):
    """Share of clean samples that are wrongly flagged."""
    labels = np.asarray(labels, bool)
    return float((np.asarray(scores)[~labels] >= threshold).mean()) if (~labels).any() else float("nan")


def collect(config, priors, canonical, fault, severity, n_episodes, starts, seed, split="val"):
    """Return features (N, T, 8, 6) and masks (N, T, 8) for one fault condition."""
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(starts), size=min(n_episodes, len(starts)), replace=False)
    feats_all, masks_all = [], []
    for i in selected:
        env = gymnasium.wrappers.TimeLimit(
            CorruptionWrapper(
                MicrogridEnv(canonical, config, split), fault=fault if fault != "none" else "none", severity=severity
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
        masks_all.append(np.stack(episode_masks))
    return np.stack(feats_all), np.stack(masks_all).astype(np.float32)


def main():
    head_path = os.environ.get("HEAD_PATH") or str(ROOT / "runs" / "head_bench" / "mlp_head.pt")
    eval_eps = int(os.environ.get("EVAL_EPS", "2"))
    with open(ROOT / "configs" / "env.yaml") as f:
        config = EnvConfig.from_dict(yaml.safe_load(f))
    canonical = ROOT / "data" / "processed" / "canonical.parquet"
    core = MicrogridEnv(canonical, config, "train")
    weeks = build_splits(core.frame, embargo_steps=96, seed=0)
    priors = SitePriors.fit(core.frame, row_split_mask(core.frame, weeks, "train"))
    del core
    val_starts = MicrogridEnv(canonical, config, "val").valid_starts["val"]
    head = NumpyHead(head_path)
    print(f"head: {head_path}  ({eval_eps} val episodes per condition)")

    feats_clean, _ = collect(config, priors, canonical, "none", 0, eval_eps, val_starts, 100)
    head_clean = head.p(feats_clean.reshape(-1, 8, 6))
    rule_clean = np.stack([rule_reliability(x) for x in feats_clean.reshape(-1, 8, 6)])
    print("\n== clean-episode mean p(corrupted) per channel (the channel prior) ==")
    print("  head:", "  ".join(f"{c}={head_clean[:, i].mean():.3f}" for i, c in enumerate(CHANNEL_NAMES)))
    print("  rule:", "  ".join(f"{c}={1 - rule_clean[:, i].mean():.3f}" for i, c in enumerate(CHANNEL_NAMES)))

    print("\n== pooled vs channel-matched AUROC ==")
    print(f"{'cond':>6} {'mask%':>6} | {'rule pool':>9} {'head pool':>9} | channel-matched (head / rule)")
    rows = [
        dict(
            cond="clean",
            mask_pct=0.0,
            n_pos=0,
            n_samples=int(head_clean.size),
            rule_recall=float("nan"),
            head_recall=float("nan"),
            rule_fpr=float((1 - rule_clean >= THRESHOLD).mean()),
            head_fpr=float((head_clean >= THRESHOLD).mean()),
            rule_pooled=float("nan"),
            head_pooled=float("nan"),
            head_cm=float("nan"),
            rule_cm=float("nan"),
        )
    ]
    for fault in ["F1", "F2", "F3", "F4", "F5", "F6a", "F6b"]:
        for severity in [1, 2, 3]:
            feats_eval, masks_eval = collect(
                config, priors, canonical, fault, severity, eval_eps, val_starts, 100 + severity * 10 + ord(fault[0])
            )
            feats, masks = feats_eval.reshape(-1, 8, 6), masks_eval.reshape(-1, 8)
            head_scores = head.p(feats)
            rule_scores = 1 - np.stack([rule_reliability(x) for x in feats])
            channel_auroc = [
                (CHANNEL_NAMES[c], auroc(masks[:, c], head_scores[:, c]), auroc(masks[:, c], rule_scores[:, c]))
                for c in range(8)
                if not np.isnan(auroc(masks[:, c], head_scores[:, c]))
            ]
            print(
                f"{fault + str(severity):>6} {100 * masks.mean():>5.1f}% | "
                f"{auroc(masks.ravel(), rule_scores.ravel()):>9.3f} {auroc(masks.ravel(), head_scores.ravel()):>9.3f} | "
                + (
                    "  ".join(f"{name}:{head_auc:.2f}/{rule_auc:.2f}" for name, head_auc, rule_auc in channel_auroc)
                    or "undefined - fault masks whole channels, no within-channel negatives"
                )
            )
            rows.append(
                dict(
                    cond=f"{fault}{severity}",
                    mask_pct=100 * masks.mean(),
                    n_pos=int(masks.sum()),
                    n_samples=int(masks.size),
                    rule_recall=recall(masks.ravel(), rule_scores.ravel()),
                    head_recall=recall(masks.ravel(), head_scores.ravel()),
                    rule_fpr=fpr(masks.ravel(), rule_scores.ravel()),
                    head_fpr=fpr(masks.ravel(), head_scores.ravel()),
                    rule_pooled=auroc(masks.ravel(), rule_scores.ravel()),
                    head_pooled=auroc(masks.ravel(), head_scores.ravel()),
                    head_cm=float(np.mean([head_auc for _, head_auc, _ in channel_auroc]))
                    if channel_auroc
                    else float("nan"),
                    rule_cm=float(np.mean([rule_auc for _, _, rule_auc in channel_auroc]))
                    if channel_auroc
                    else float("nan"),
                )
            )
    out_path = ROOT / "runs" / "head_bench" / ("channel_matched_" + Path(head_path).stem + f"_eps{eval_eps}.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

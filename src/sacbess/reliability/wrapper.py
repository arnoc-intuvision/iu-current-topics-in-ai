"""Reliability-aware state encoding: gates unreliable sensor values and appends reliability flags."""

from __future__ import annotations

import gymnasium
import numpy as np

from ..data.channels import OBS_CHANNELS
from ..data.splits import build_splits, row_split_mask
from .deterministic import rule_reliability
from .features import (
    N_SENSOR,
    SENSOR_MAX,
    SENSOR_MIN,
    ReliabilityFeatures,
    SitePriors,
)

RELIABILITY_FLAG_CHANNELS = (
    [f"{c}__r" for c in OBS_CHANNELS[:N_SENSOR]]
    + [f"{c}__v" for c in OBS_CHANNELS[:N_SENSOR]]
    + [f"{c}__tau" for c in OBS_CHANNELS[:N_SENSOR]]
)
RELIABILITY_OBS_CHANNELS = OBS_CHANNELS + RELIABILITY_FLAG_CHANNELS
RELIABILITY_OBS_DIM = len(RELIABILITY_OBS_CHANNELS)

_PRIOR_CACHE: dict = {}


def _get_priors(core) -> SitePriors:
    """Fit the site priors once per dataset."""
    key = str(core.canonical_path)
    if key not in _PRIOR_CACHE:
        weeks = build_splits(core.frame, embargo_steps=96, seed=0)
        train_mask = row_split_mask(core.frame, weeks, "train")
        _PRIOR_CACHE[key] = SitePriors.fit(core.frame, train_mask)
    return _PRIOR_CACHE[key]


class ReliabilityWrapper(gymnasium.ObservationWrapper):
    """Scores each sensor channel with the rule (S2) or the learned head (S3).

    Low-reliability values are pulled towards the channel's recent median, and three flags per
    channel (reliability, validity, staleness) are appended: observation 22 -> 46.
    """

    def __init__(self, env, mode: str = "S2", head_path: str | None = None, alpha: float = 0.2):
        super().__init__(env)
        assert mode in ("S2", "S3")
        self.mode = mode
        self.alpha = alpha
        self.core = env.unwrapped
        self.head = None
        if mode == "S3":
            import torch

            checkpoint = torch.load(head_path, map_location="cpu")
            kind = checkpoint.get("kind") if isinstance(checkpoint, dict) else None
            if kind == "conv":
                from .conv_head import FrozenConvHead

                self.head = FrozenConvHead(head_path)
            else:
                from .learned_head import FrozenHead

                self.head = FrozenHead(head_path)
        self.priors = _get_priors(self.core)
        self.features = ReliabilityFeatures(self.priors)
        low = np.concatenate([SENSOR_MIN, self.core.observation_space.low[N_SENSOR:]])
        high = np.concatenate([SENSOR_MAX, self.core.observation_space.high[N_SENSOR:]])
        low = np.concatenate([low, np.zeros(3 * N_SENSOR)])
        high = np.concatenate([high, np.ones(3 * N_SENSOR)])
        self.observation_space = gymnasium.spaces.Box(low, high, dtype=np.float64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.features.reset()
        if self.head is not None and hasattr(self.head, "reset"):
            self.head.reset()
        processed_obs = self._process(obs, info)
        info = dict(info)
        info["reliability"] = self.last_reliability.copy()
        return processed_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        processed_obs = self._process(obs, info)
        info = dict(info)
        info["reliability"] = self.last_reliability.copy()
        return processed_obs, reward, terminated, truncated, info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return observation

    def _process(self, obs: np.ndarray, info: dict) -> np.ndarray:
        """Score, gate and flag one observation."""
        pos = info.get("obs_pos", self.core.pos)
        feats, fallback = self.features.step(obs, pos)
        if self.mode == "S3":
            reliability = self.head.predict_reliability(feats)
        else:
            reliability = rule_reliability(feats)
        self.last_reliability = reliability
        weight = self.alpha + (1.0 - self.alpha) * reliability
        weight = np.where(feats[:, 0] > 0.5, weight, 0.0)
        gated = obs[:N_SENSOR] * weight + fallback * (1.0 - weight)
        gated = np.clip(gated, SENSOR_MIN, SENSOR_MAX)
        out = obs.copy()
        out[:N_SENSOR] = gated
        return np.concatenate([out, reliability, feats[:, 0], feats[:, 1]])

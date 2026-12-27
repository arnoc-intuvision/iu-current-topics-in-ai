"""Adds upcoming tariffs and the time of day to the observation.

The tariff schedule is known in advance, so these features are never corrupted by F1-F5.
"""

from __future__ import annotations

import gymnasium
import numpy as np

FORWARD_HORIZON_STEPS = (4, 8, 12, 24, 48, 96)  # 1, 2, 3, 6, 12 and 24 h (Sage et al., arXiv:2410.20005)


class DispatchFeatures(gymnasium.Wrapper):
    """Appends six normalised future tariffs and the time of day to the observation."""

    def __init__(self, env):
        super().__init__(env)
        core = env.unwrapped
        self._tariff = core.tariff
        self._n_rows = len(self._tariff)
        self._max_tariff = float(self._tariff.max())
        timestamps = core.frame.index
        self._hour_of_day = (timestamps.hour * 4 + timestamps.minute // 15).to_numpy() / 95.0
        n_features = len(FORWARD_HORIZON_STEPS) + 1
        obs_dim = env.observation_space.shape[0] + n_features
        low = np.concatenate([env.observation_space.low, np.zeros(n_features)])
        high = np.concatenate([env.observation_space.high, np.ones(n_features)])
        self.observation_space = gymnasium.spaces.Box(low, high, dtype=np.float64)

    def _augment(self, obs: np.ndarray) -> np.ndarray:
        pos = self.env.unwrapped.pos
        forward_tariffs = [
            self._tariff[min(pos + horizon, self._n_rows - 1)] / self._max_tariff for horizon in FORWARD_HORIZON_STEPS
        ]
        return np.concatenate([obs, forward_tariffs, [self._hour_of_day[pos]]]).astype(np.float64)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs), reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._augment(obs), info

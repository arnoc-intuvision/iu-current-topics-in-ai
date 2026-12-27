"""Two-state (healthy/faulted) failure process per channel, after Rodrigues & Azevedo (2019)."""

from __future__ import annotations

import numpy as np


class MarkovChannel:
    """Fails with a fixed onset probability and stays failed for a log-normal duration."""

    def __init__(self, onset_prob: float, median_steps: float, log_sigma: float, max_steps: float):
        self.onset_prob = onset_prob
        self.median_steps = median_steps
        self.log_sigma = log_sigma
        self.max_steps = max_steps
        self._remaining_steps = 0

    def reset(self) -> None:
        self._remaining_steps = 0

    def step(self, rng: np.random.Generator) -> bool:
        """Advance one step; returns True while the channel is faulted."""
        if self._remaining_steps > 0:
            self._remaining_steps -= 1
            return True
        if rng.random() < self.onset_prob:
            duration = rng.lognormal(np.log(self.median_steps), self.log_sigma)
            self._remaining_steps = int(min(np.ceil(duration), self.max_steps)) - 1
            return True
        return False

    @property
    def faulted(self) -> bool:
        return self._remaining_steps > 0

"""Injects sensor faults into the observation. Reward and dynamics keep using the true data."""

from __future__ import annotations

import gymnasium
import numpy as np

from ..data.channels import (
    DATA_IDX,
    IRR_IDX,
    METER_IDX,
    OBS_CHANNELS,
    SENSOR_IDX,
    WEATHER_IDX,
)
from ..env.microgrid_env import MicrogridEnv
from .faults import SEVERITY_TABLES, STEPS_PER_H, TRAIN_FAULTS
from .markov import MarkovChannel

SEED_STREAM_OFFSET = 7919  # keeps fault randomness independent of the env seed
MIN_FLAGGED_BIAS = 1e-3
STEPS_PER_30_DAYS = 30 * 24 * STEPS_PER_H


class CorruptionWrapper(gymnasium.ObservationWrapper):
    """Applies one fault (F1-F6) at one severity (0-3) to the raw observation.

    fault="MIX_TRAIN" draws a random F1-F4 fault and severity for each episode.
    The ground-truth mask is reported in info["corruption_mask"], never in the observation.
    """

    def __init__(
        self,
        env: MicrogridEnv,
        fault: str | None = "F1",
        severity: int = 2,
        sentinel: float = -999.0,
    ):
        super().__init__(env)
        self.core: MicrogridEnv = env.unwrapped
        self.requested_fault = fault
        self.requested_severity = int(severity)
        self.sentinel = sentinel
        self._rng = np.random.default_rng()
        self._fault = "none"
        self._severity = 0
        self._failure_chains: dict[int, MarkovChannel] = {}
        self._bias: dict[int, float] = {}
        self._bias_params = None
        self._drift_params = None
        self._drift_steps = 0
        self._shift_steps = 0
        self.observation_space = gymnasium.spaces.Box(-1.1e6, 1.1e6, shape=(len(OBS_CHANNELS),), dtype=np.float64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + SEED_STREAM_OFFSET)
        obs, info = self.env.reset(seed=seed, options=options)
        self._resolve_fault()
        self._init_state()
        obs, mask = self._apply_fault(obs, info.get("obs_pos", self.core.pos))
        info = dict(info)
        info["corruption_mask"] = mask
        info["fault"] = self._fault
        info["severity"] = self._severity
        info["faulted_channels"] = [OBS_CHANNELS[i] for i in np.flatnonzero(mask)]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_pos = info.get("obs_pos", self.core.pos)
        obs, mask = self._apply_fault(obs, obs_pos)
        info = dict(info)
        info["corruption_mask"] = mask
        info["fault"] = self._fault
        info["severity"] = self._severity
        info["faulted_channels"] = [OBS_CHANNELS[i] for i in np.flatnonzero(mask)]
        return obs, reward, terminated, truncated, info

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return observation

    def _resolve_fault(self) -> None:
        """Decide which fault and severity apply to this episode."""
        if self.requested_fault == "MIX_TRAIN":
            self._fault = TRAIN_FAULTS[int(self._rng.integers(len(TRAIN_FAULTS)))]
            self._severity = int(self._rng.integers(1, 4))
        elif self.requested_fault in (None, "none") or self.requested_severity == 0:
            self._fault, self._severity = "none", 0
        elif self.requested_fault == "F6":
            self._fault = "F6a"
            self._severity = self.requested_severity
        else:
            self._fault = self.requested_fault
            self._severity = self.requested_severity

    def _init_state(self) -> None:
        """Initialise the state of the selected fault."""
        self._failure_chains = {}
        self._bias = {}
        self._drift_steps = 0
        self._shift_steps = 0
        if self._fault in ("none",):
            return
        severity_table = SEVERITY_TABLES.get(self._fault.rstrip("ab") if self._fault.startswith("F6") else self._fault)
        if severity_table is None:
            raise ValueError(f"unknown fault {self._fault}")
        params = severity_table[self._severity] if self._severity > 0 else None
        if self._fault == "F1" and params:
            for channel in SENSOR_IDX:
                self._failure_chains[channel] = MarkovChannel(
                    params.onset_prob,
                    params.median_hours * STEPS_PER_H,
                    params.log_sigma,
                    params.max_hours * STEPS_PER_H,
                )
        elif self._fault == "F2" and params:
            for channel in METER_IDX:
                self._failure_chains[channel] = MarkovChannel(
                    params.onset_prob,
                    params.median_hours * STEPS_PER_H,
                    params.log_sigma,
                    params.max_hours * STEPS_PER_H,
                )
        elif self._fault == "F4" and params:
            self._bias_params = params
            for channel in IRR_IDX:
                self._bias[channel] = float(self._rng.normal(0.0, params.stationary_std))
        elif self._fault == "F6a" and params or self._fault == "F6b" and params:
            sign = 1 if self._rng.random() < 0.5 else -1
            self._shift_steps = sign * params.shift_steps

    def _apply_fault(self, obs: np.ndarray, obs_pos: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the corrupted observation and its ground-truth mask."""
        mask = np.zeros(len(OBS_CHANNELS), dtype=bool)
        if self._fault == "none" or self._severity == 0:
            return obs, mask
        obs = obs.copy()

        if self._fault == "F1":  # dropout
            params = SEVERITY_TABLES["F1"][self._severity]
            for channel, chain in self._failure_chains.items():
                if chain.step(self._rng):
                    obs[channel] = self.sentinel
                    mask[channel] = True

        elif self._fault == "F2":  # stuck at zero
            for channel, chain in self._failure_chains.items():
                if chain.step(self._rng):
                    obs[channel] = 0.0
                    mask[channel] = True

        elif self._fault == "F3":  # spike or sentinel
            params = SEVERITY_TABLES["F3"][self._severity]
            for channel in SENSOR_IDX:
                if self._rng.random() < params.spike_prob:
                    if self._rng.random() < params.sentinel_prob:
                        obs[channel] = params.sentinel_value
                    else:
                        magnitude = 10 ** self._rng.uniform(
                            np.log10(params.magnitude_min), np.log10(params.magnitude_max)
                        )
                        obs[channel] = magnitude * (1 if self._rng.random() < 0.5 else -1)
                    mask[channel] = True

        elif self._fault == "F4":  # drifting irradiance bias
            params = self._bias_params
            for channel in IRR_IDX:
                bias = self._bias[channel]
                bias = (
                    bias
                    + params.reversion_rate * (0.0 - bias)
                    + params.stationary_std * np.sqrt(2 * params.reversion_rate) * self._rng.normal()
                )
                self._bias[channel] = bias
                obs[channel] = obs[channel] * (1.0 + bias)
                if abs(bias) > MIN_FLAGGED_BIAS:
                    mask[channel] = True

        elif self._fault == "F5":  # grid-meter drift
            params = SEVERITY_TABLES["F5"][self._severity]
            drift = params.drift_per_30_days * self._drift_steps / STEPS_PER_30_DAYS
            for channel in (1, 2):
                obs[channel] = obs[channel] * (1.0 + drift)
                if drift > MIN_FLAGGED_BIAS:
                    mask[channel] = True
            self._drift_steps += 1

        elif self._fault == "F6a":  # all data channels shifted in time
            source_pos = max(obs_pos - self._shift_steps, 0)
            source_row = self.core.raw_obs_at(source_pos)
            for channel in DATA_IDX:
                mask[channel] = True
                obs[channel] = source_row[channel]

        elif self._fault == "F6b":  # only weather and forecast shifted in time
            source_pos = max(obs_pos - self._shift_steps, 0)
            source_row = self.core.raw_obs_at(source_pos)
            for channel in WEATHER_IDX:
                mask[channel] = True
                obs[channel] = source_row[channel]

        return obs, mask

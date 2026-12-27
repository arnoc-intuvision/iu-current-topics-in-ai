"""Gymnasium environment of the site: grid, solar PV, battery and load at 15-minute steps.

Reward and dynamics always use the true data; only the observation can be corrupted.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import gymnasium
import numpy as np
import pandas as pd

from ..data.channels import (
    CHARGE_HEADROOM_IDX,
    DISCHARGE_HEADROOM_IDX,
    EXPOSURE_IDX,
    OBS_CHANNELS,
    SOC_IDX,
)
from .battery import Battery
from .config import EnvConfig

OBS_LOW_RAW = np.array(
    [-1000, -1000, -1000, 0, 0, -40, -40, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1],
    dtype=np.float64,
)
OBS_HIGH_RAW = np.array(
    [2000, 2000, 2000, 1500, 1500, 100, 100, 1500, 1000, 1000, 1000, 10, 1500, 1, 1000, 1000, 1, 1, 1, 1, 1, 1],
    dtype=np.float64,
)


class MicrogridEnv(gymnasium.Env):
    """Action in [-1, 1]: fraction of rated battery power, positive = discharge."""

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        canonical_path: str | Path,
        config: EnvConfig | None = None,
        split: str = "train",
        scaler_path: str | Path | None = None,
    ):
        super().__init__()
        self.config = config or EnvConfig()
        self.split = split
        self.canonical_path = Path(canonical_path)
        frame = pd.read_parquet(self.canonical_path)
        self.frame = frame
        self.n_rows = len(frame)
        self.dt_h = self.config.dt_h

        starts_path = self.canonical_path.parent / "episode_starts.parquet"
        starts = pd.read_parquet(starts_path)
        self.valid_starts = {
            s: starts.loc[starts["split"] == s, "start_idx"].to_numpy() for s in ["train", "val", "test"]
        }
        if len(self.valid_starts[split]) == 0:
            raise ValueError(f"no valid episode starts for split '{split}'")

        self._build_features()

        if scaler_path is None:
            scaler_path = self.canonical_path.parent / "scaler.npz"
        scaler = np.load(scaler_path)
        self.obs_lo = scaler["obs_lo"]
        self.obs_hi = scaler["obs_hi"]
        self.obs_span = np.where(self.obs_hi - self.obs_lo > 0, self.obs_hi - self.obs_lo, 1.0)

        self.battery = Battery(self.config.battery)
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float64)
        self.observation_space = gymnasium.spaces.Box(OBS_LOW_RAW, OBS_HIGH_RAW, dtype=np.float64)
        self._pos = 0
        self._start = 0
        self._steps = 0
        self._window_import_kwh = 0.0
        self._running_peak_kw = 0.0
        self._initial_peak_kw = 0.0
        self._episode_energy_cost = 0.0
        self._episode_demand_charge = 0.0

    def _build_features(self) -> None:
        """Precompute the observation channels that do not depend on the battery."""
        frame = self.frame
        n_rows = self.n_rows
        features = np.zeros((n_rows, len(OBS_CHANNELS)))
        features[:, 0] = frame["pm1_kw"]
        features[:, 1] = frame["pm0_a_kw"]
        features[:, 2] = frame["pm0_b_kw"]
        features[:, 3] = frame["irr1_wm2"]
        features[:, 4] = frame["irr2_wm2"]
        features[:, 5] = frame["irr1_temp_c"]
        features[:, 6] = frame["irr2_temp_c"]
        features[:, 7] = frame["sat_gti_wm2"]
        features[:, 8] = frame["fcst_pv_t1h_kw"]
        features[:, 9] = frame["fcst_pv_t3h_kw"]
        features[:, 10] = frame["fcst_pv_t6h_kw"]
        features[:, 11] = frame["tariff_zar_kwh"]
        timestamps = frame.index
        hour_of_day = timestamps.hour + timestamps.minute / 60.0
        features[:, 16] = np.sin(2 * np.pi * hour_of_day / 24.0)
        features[:, 17] = np.cos(2 * np.pi * hour_of_day / 24.0)
        day_of_week = timestamps.dayofweek
        features[:, 18] = np.sin(2 * np.pi * day_of_week / 7.0)
        features[:, 19] = np.cos(2 * np.pi * day_of_week / 7.0)
        day_of_year = timestamps.dayofyear
        features[:, 20] = np.sin(2 * np.pi * day_of_year / 365.25)
        features[:, 21] = np.cos(2 * np.pi * day_of_year / 365.25)
        self.features = features
        self.load_kw = frame["load_kw_true"].to_numpy()
        self.pv_kw = frame["pv_kw_true"].to_numpy()
        self.tariff = frame["tariff_zar_kwh"].to_numpy()
        self.slots = frame["tou_slot"].to_numpy()
        self.month_peak_kw = frame["month_to_date_peak_kw"].to_numpy()

    @property
    def pos(self) -> int:
        return self._pos

    def raw_obs_at(self, pos: int) -> np.ndarray:
        """Uncorrupted observation row at another time step (used by the F6 time shift)."""
        return self.features[pos].copy()

    def _assemble_obs(self) -> np.ndarray:
        """Add running demand peak, SoC and power headroom to the precomputed channels."""
        obs = self.features[self._pos].copy()
        charge_headroom_kw, discharge_headroom_kw = self.battery.headrooms(self.dt_h)
        obs[EXPOSURE_IDX[0]] = self._running_peak_kw
        obs[SOC_IDX[0]] = self.battery.soc
        obs[CHARGE_HEADROOM_IDX[0]] = charge_headroom_kw
        obs[DISCHARGE_HEADROOM_IDX[0]] = discharge_headroom_kw
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        if "start_idx" in options:
            start = int(options["start_idx"])
        else:
            starts = self.valid_starts[self.split]
            start = int(starts[self.np_random.integers(len(starts))])
        self._start = start
        self._pos = start
        self._steps = 0
        soc_lo, soc_hi = self.config.initial_soc_range
        self.battery.reset(self.np_random.uniform(soc_lo, soc_hi))
        self._initial_peak_kw = float(self.month_peak_kw[start])
        self._running_peak_kw = self._initial_peak_kw
        self._window_import_kwh = 0.0
        self._episode_energy_cost = 0.0
        self._episode_demand_charge = 0.0
        info = self._info_dict(0.0, 0.0, action_applied_kw=0.0, clipped=False)
        info["obs_pos"] = self._pos
        return self._assemble_obs(), info

    def step(self, action):
        action_fraction = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        desired_kw = action_fraction * self.config.battery.max_power_kw

        baseline_net_kw = self.load_kw[self._pos] - self.pv_kw[self._pos]
        guard_clamped_kw = 0.0
        if self.config.charge_guard and desired_kw < 0.0:
            # Charge guard: keep the 30-min import window below the running demand peak
            if self._pos % 2 == 0:  # first half of the 30-min window
                banked_kwh = 0.0
                next_net_kw = (
                    self.load_kw[self._pos + 1] - self.pv_kw[self._pos + 1]
                    if self._pos + 1 < self.n_rows
                    else baseline_net_kw
                )
                reserved_kwh = max(baseline_net_kw, 0.0) * self.dt_h + max(next_net_kw, 0.0) * self.dt_h
            else:  # second half
                banked_kwh = self._window_import_kwh
                reserved_kwh = max(baseline_net_kw, 0.0) * self.dt_h
            charge_budget_kwh = max(
                0.0,
                (self._running_peak_kw - self.config.guard_margin_kw) * 0.5 - banked_kwh - reserved_kwh,
            )
            charge_headroom_kw, _ = self.battery.headrooms(self.dt_h)
            max_charge_kwh = min(charge_headroom_kw * self.dt_h, charge_budget_kwh)
            allowed_kw = max_charge_kwh / self.dt_h
            if -desired_kw > allowed_kw:
                guard_clamped_kw = -desired_kw - allowed_kw
                desired_kw = -allowed_kw

        soc_kwh_before = self.battery.soc * self.config.battery.capacity_kwh
        applied_kw, charge_kw, discharge_kw = self.battery.step(desired_kw, self.dt_h)
        clipped = abs(applied_kw - desired_kw) > 1e-9

        load_kw = self.load_kw[self._pos]
        pv_kw = self.pv_kw[self._pos]
        net_kw = load_kw - pv_kw + charge_kw - discharge_kw
        import_kw = max(net_kw, 0.0)
        export_kw = max(-net_kw, 0.0)
        import_kwh = import_kw * self.dt_h
        export_kwh = export_kw * self.dt_h

        tariff = self.tariff[self._pos]
        energy_cost = import_kwh * tariff - export_kwh * self.config.export_credit_zar_per_kwh

        # Demand charge applies when a completed 30-min window exceeds the running peak
        demand_charge = 0.0
        window_kw = 0.0
        if self._pos % 2 == 0:
            self._window_import_kwh = import_kwh
        else:
            self._window_import_kwh += import_kwh
            window_kw = self._window_import_kwh / 0.5
            if window_kw > self._running_peak_kw:
                demand_charge = (window_kw - self._running_peak_kw) * self.config.demand_charge_rate_zar_per_kw
                self._running_peak_kw = window_kw
            self._window_import_kwh = 0.0

        self._episode_energy_cost += energy_cost
        self._episode_demand_charge += demand_charge
        reward = -(energy_cost + demand_charge) * self.config.reward_scale
        if self.config.shaping_lambda_zar_per_kwh > 0.0:
            soc_kwh_after = self.battery.soc * self.config.battery.capacity_kwh
            value_per_kwh = self.config.shaping_lambda_zar_per_kwh
            reward += (
                (self.config.shaping_gamma * soc_kwh_after - soc_kwh_before) * value_per_kwh * self.config.reward_scale
            )

        info = self._info_dict(
            energy_cost,
            demand_charge,
            action_applied_kw=applied_kw,
            clipped=clipped,
            action_raw=action_fraction,
            import_kw=import_kw,
            export_kw=export_kw,
            import_kwh=import_kwh,
            export_kwh=export_kwh,
            window_demand_kw=window_kw,
            charge_kw=charge_kw,
            discharge_kw=discharge_kw,
            desired_kw=desired_kw,
            guard_clamped_kw=guard_clamped_kw,
        )
        info["obs_pos"] = self._pos + 1
        self._pos += 1
        self._steps += 1
        terminated = False
        truncated = False
        return self._assemble_obs(), reward, terminated, truncated, info

    def _info_dict(
        self,
        energy_cost: float,
        demand_charge: float,
        action_applied_kw: float,
        clipped: bool,
        action_raw: float = 0.0,
        import_kw: float = 0.0,
        export_kw: float = 0.0,
        import_kwh: float = 0.0,
        export_kwh: float = 0.0,
        window_demand_kw: float = 0.0,
        charge_kw: float = 0.0,
        discharge_kw: float = 0.0,
        desired_kw: float = 0.0,
        guard_clamped_kw: float = 0.0,
    ) -> dict:
        return {
            "timestamp": str(self.frame.index[self._pos]),
            "pos": int(self._pos),
            "step": int(self._steps),
            "split": self.split,
            "tou_slot": self.slots[self._pos],
            "tariff_zar_kwh": float(self.tariff[self._pos]),
            "load_kw": float(self.load_kw[self._pos]),
            "pv_kw": float(self.pv_kw[self._pos]),
            "import_kw": float(import_kw),
            "export_kw": float(export_kw),
            "import_kwh": float(import_kwh),
            "export_kwh": float(export_kwh),
            "charge_kw": float(charge_kw),
            "discharge_kw": float(discharge_kw),
            "soc": float(self.battery.soc),
            "action_raw": float(action_raw),
            "action_desired_kw": float(desired_kw),
            "action_applied_kw": float(action_applied_kw),
            "clipped": bool(clipped),
            "guard_clamped_kw": float(guard_clamped_kw),
            "energy_cost_zar": float(energy_cost),
            "demand_charge_zar": float(demand_charge),
            "window_demand_kw": float(window_demand_kw),
            "running_peak_kw": float(self._running_peak_kw),
            "initial_peak_kw": float(self._initial_peak_kw),
            "episode_energy_cost_zar": float(self._episode_energy_cost),
            "episode_demand_charge_zar": float(self._episode_demand_charge),
        }

    def scale_obs(self, obs: np.ndarray) -> np.ndarray:
        """Scale channels 0-15 to [-1, 1]; time encodings already are."""
        scaled = obs.copy()
        cols = list(range(16))
        scaled[cols] = (obs[cols] - self.obs_lo[cols]) / self.obs_span[cols] * 2.0 - 1.0
        return scaled


class ScaleObservation(gymnasium.ObservationWrapper):
    """Applies MicrogridEnv.scale_obs; reliability flags pass through unscaled."""

    def __init__(self, env):
        super().__init__(env)
        self.base_env = env.unwrapped
        dim = env.observation_space.shape[0]
        self.observation_space = gymnasium.spaces.Box(-50.0, 50.0, shape=(dim,), dtype=np.float64)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return self.base_env.scale_obs(obs)


def make_env(
    canonical_path: str | Path,
    config: EnvConfig | None = None,
    split: str = "train",
    time_limit: bool = True,
) -> MicrogridEnv:
    """Plain environment without corruption, reliability or scaling."""
    env = MicrogridEnv(canonical_path, config, split)
    if time_limit:
        env = gymnasium.wrappers.TimeLimit(env, max_episode_steps=env.config.episode_steps)
    return env

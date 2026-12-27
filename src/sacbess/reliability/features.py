"""Detection features per sensor channel, computed online from the corrupted stream.

Feature columns: 0 valid, 1 staleness, 2 Hampel outlier score, 3 step change,
4-5 physical residuals. Site priors are fitted on training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

N_SENSOR = 8
FEAT_DIM = 6
WINDOW = 32  # 8 h rolling window
STALENESS_CAP_STEPS = 96
STALENESS_ALARM_STEPS = 8
HAMPEL_Z_ALARM = 6.0

SENSOR_MIN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -40.0, -40.0, 0.0])
SENSOR_MAX = np.array([2000.0, 2000.0, 2000.0, 1500.0, 1500.0, 100.0, 100.0, 1500.0])
SOLAR_GATED = np.array([True, False, False, True, True, True, True, True])  # staleness counts in daylight only
CHANGE_DEADBAND = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.05, 0.05, 0.5])
MAD_FLOOR = np.array([0.4, 0.4, 0.4, 1.0, 1.0, 0.05, 0.05, 1.0])
MAX_CHANGE_PER_STEP = np.array([600.0, 600.0, 600.0, 600.0, 600.0, 3.0, 3.0, 600.0])
SENTINELS = (-999.0, 888.89)


@dataclass
class SitePriors:
    """Expected site behaviour per time step: irradiance ceiling, daylight, PV yield, load profiles."""

    ceiling: np.ndarray
    daylight: np.ndarray
    pv_per_irradiance: float
    profile_pm0_a: np.ndarray
    profile_pm0_b: np.ndarray
    quarter: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame, train_mask: np.ndarray) -> SitePriors:
        sat = frame["sat_gti_wm2"].to_numpy()
        month = frame.index.month.to_numpy()
        hour = frame.index.hour.to_numpy()
        month_hour = (month - 1) * 24 + hour
        ceiling = np.zeros(len(frame))
        for key in np.unique(month_hour):
            rows = train_mask & (month_hour == key)
            reference = sat[rows] if rows.sum() >= 8 else sat[train_mask]
            ceiling[month_hour == key] = np.quantile(reference, 0.90)
        daylight = ceiling > 20.0
        train_daylight = train_mask & daylight
        irradiance_sum = sat[train_daylight].sum()
        pv_per_irradiance = (
            float(frame["pm1_kw"].to_numpy()[train_daylight].sum() / irradiance_sum) if irradiance_sum > 0 else 0.0
        )
        quarter = (frame.index.hour * 4 + frame.index.minute // 15).to_numpy()
        day_of_week = frame.index.dayofweek.to_numpy()
        week_quarter = day_of_week * 96 + quarter
        profile_pm0_a = np.zeros(len(frame))
        profile_pm0_b = np.zeros(len(frame))
        for key in np.unique(week_quarter):
            rows = train_mask & (week_quarter == key)
            reference_a = frame["pm0_a_kw"].to_numpy()[rows]
            reference_b = frame["pm0_b_kw"].to_numpy()[rows]
            profile_pm0_a[week_quarter == key] = (
                np.median(reference_a) if rows.sum() >= 8 else np.median(frame["pm0_a_kw"].to_numpy()[train_mask])
            )
            profile_pm0_b[week_quarter == key] = (
                np.median(reference_b) if rows.sum() >= 8 else np.median(frame["pm0_b_kw"].to_numpy()[train_mask])
            )
        return cls(ceiling, daylight, pv_per_irradiance, profile_pm0_a, profile_pm0_b, quarter)


class ReliabilityFeatures:
    """Rolling per-episode state; call reset() at the start of each episode."""

    def __init__(self, priors: SitePriors):
        self.priors = priors
        self._staleness = np.zeros(N_SENSOR)
        self._previous = np.full(N_SENSOR, np.nan)
        self._raw_window: list[np.ndarray] = []
        self._valid_window: list[np.ndarray] = []
        self._fallback = np.full(N_SENSOR, np.nan)

    def reset(self) -> None:
        self._staleness = np.zeros(N_SENSOR)
        self._previous = np.full(N_SENSOR, np.nan)
        self._raw_window = []
        self._valid_window = []
        self._fallback = np.full(N_SENSOR, np.nan)

    def step(self, obs: np.ndarray, pos: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the (8, 6) feature matrix and the fallback value of each channel."""
        values = obs[:N_SENSOR].astype(float)
        daylight = bool(self.priors.daylight[pos])

        valid = np.array(
            [
                (not np.isnan(value))
                and (SENSOR_MIN[channel] - 1e-9 <= value <= SENSOR_MAX[channel] + 1e-9)
                and all(abs(value - sentinel) > 1e-6 for sentinel in SENTINELS)
                for channel, value in enumerate(values)
            ]
        )

        previous = np.where(np.isnan(self._previous), values, self._previous)
        changed = np.abs(values - previous) > CHANGE_DEADBAND
        clock_running = np.array([daylight if SOLAR_GATED[channel] else True for channel in range(N_SENSOR)])
        self._staleness = np.where(changed, 0.0, self._staleness + clock_running.astype(float))
        self._previous = values.copy()

        self._raw_window.append(values.copy())
        if len(self._raw_window) > WINDOW:
            self._raw_window.pop(0)
        window = np.stack(self._raw_window)
        if len(self._raw_window) >= 4:
            median = np.median(window, axis=0)
            mad = np.median(np.abs(window - median), axis=0)
            hampel_z = np.abs(values - median) / (1.4826 * mad + MAD_FLOOR)
        else:
            hampel_z = np.zeros(N_SENSOR)
        hampel_norm = np.clip(hampel_z / 10.0, 0.0, 1.0)
        jump_ratio = np.minimum(np.abs(values - previous) / MAX_CHANGE_PER_STEP, 2.0) / 2.0

        self._valid_window.append(np.where(valid, values, np.nan))
        if len(self._valid_window) > WINDOW:
            self._valid_window.pop(0)
        if self._valid_window:
            valid_window = np.stack(self._valid_window)
            with np.errstate(all="ignore"):
                valid_median = (
                    np.nanmedian(valid_window, axis=0)
                    if not np.isnan(valid_window).all()
                    else np.full(N_SENSOR, np.nan)
                )
            has_median = ~np.isnan(valid_median)
            self._fallback[has_median] = valid_median[has_median]
        fallback = np.where(np.isnan(self._fallback), values, self._fallback)

        residuals = self._residuals(values, pos)

        feats = np.zeros((N_SENSOR, FEAT_DIM))
        feats[:, 0] = valid.astype(float)
        feats[:, 1] = np.minimum(self._staleness, STALENESS_CAP_STEPS) / STALENESS_CAP_STEPS
        feats[:, 2] = hampel_norm
        feats[:, 3] = jump_ratio
        feats[:, 4] = residuals[:, 0]
        feats[:, 5] = residuals[:, 1]
        return feats, fallback

    def _residuals(self, values: np.ndarray, pos: int) -> np.ndarray:
        """Normalised disagreement between each channel and its physical reference."""
        priors = self.priors
        residuals = np.zeros((N_SENSOR, 2))
        irr1, irr2, sat = values[3], values[4], values[7]
        pair_tolerance = (5.0 + 0.025 * max(irr1, irr2, 0.0)) * np.sqrt(2.0) + 1e-6
        pair_residual = min(abs(irr1 - irr2) / pair_tolerance, 5.0) / 5.0
        residuals[3, 0] = pair_residual
        residuals[4, 0] = pair_residual
        ceiling = priors.ceiling[pos]
        for channel, irradiance in ((3, irr1), (4, irr2)):
            residuals[channel, 1] = min(max(irradiance - ceiling, 0.0) / 50.0, 5.0) / 5.0
        expected_pv = priors.pv_per_irradiance * irr1
        residuals[0, 0] = min(abs(values[0] - expected_pv) / (0.2 * max(expected_pv, 150.0)), 5.0) / 5.0
        for channel, profile in ((1, priors.profile_pm0_a[pos]), (2, priors.profile_pm0_b[pos])):
            residuals[channel, 0] = min(abs(values[channel] - profile) / (0.25 * max(profile, 80.0)), 5.0) / 5.0
        temp_ratio = abs(values[5] - values[6]) / 1.4
        residuals[5, 0] = min(temp_ratio, 5.0) / 5.0
        residuals[6, 0] = residuals[5, 0]
        residuals[7, 0] = min(abs(sat - irr1) / (20.0 + 0.1 * max(irr1, 0.0) + 1e-6), 5.0) / 5.0
        return residuals

    def alarms(self, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid = feats[:, 0] > 0.5
        stale = (feats[:, 1] * STALENESS_CAP_STEPS) >= STALENESS_ALARM_STEPS
        return valid, stale

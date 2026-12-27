"""Parameters of the six sensor faults at severities 1-3.

Severity 2 of F1-F4 is fitted to the 13-month data-quality audit of the site.
F5 and F6 are held out from training and use design values.
"""

from __future__ import annotations

from dataclasses import dataclass

DT_H = 0.25
STEPS_PER_H = 4


@dataclass
class DropoutParams:
    """F1: channel drops out and reports a sentinel value."""

    onset_prob: float
    median_hours: float
    log_sigma: float
    max_hours: float


@dataclass
class ZeroStuckParams:
    """F2: meter is stuck at zero."""

    onset_prob: float
    median_hours: float
    log_sigma: float
    max_hours: float


@dataclass
class SpikeParams:
    """F3: single-sample spike or platform sentinel."""

    spike_prob: float
    magnitude_min: float
    magnitude_max: float
    sentinel_prob: float
    sentinel_value: float


@dataclass
class BiasParams:
    """F4: slowly drifting irradiance bias (Ornstein-Uhlenbeck process)."""

    stationary_std: float
    reversion_rate: float


@dataclass
class DriftParams:
    """F5: linear drift on both grid meters."""

    drift_per_30_days: float


@dataclass
class TimeShiftParams:
    """F6: channels are misaligned in time."""

    shift_steps: int


SEVERITY_TABLES: dict[str, dict[int, dict]] = {
    "F1": {
        1: DropoutParams(3.8e-4, 6.0, 1.2, 200.0),
        2: DropoutParams(7.6e-4, 12.0, 1.3, 330.0),
        3: DropoutParams(1.9e-3, 24.0, 1.4, 430.0),
    },
    "F2": {
        1: ZeroStuckParams(1.85e-4, 3.0, 1.0, 24.0),
        2: ZeroStuckParams(3.7e-4, 6.0, 1.1, 32.0),
        3: ZeroStuckParams(9.25e-4, 12.0, 1.2, 48.0),
    },
    "F3": {
        1: SpikeParams(6.6e-5, 1e4, 1e6, 0.15, 888.89),
        2: SpikeParams(1.3e-4, 1e4, 1e6, 0.15, 888.89),
        3: SpikeParams(3.3e-4, 1e4, 1e6, 0.15, 888.89),
    },
    "F4": {
        1: BiasParams(0.01, 1.0 / 1920.0),
        2: BiasParams(0.0385, 1.0 / 1920.0),
        3: BiasParams(0.08, 1.0 / 1920.0),
    },
    "F5": {1: DriftParams(0.02), 2: DriftParams(0.05), 3: DriftParams(0.10)},
    "F6": {1: TimeShiftParams(1), 2: TimeShiftParams(4), 3: TimeShiftParams(12)},
}

TRAIN_FAULTS = ["F1", "F2", "F3", "F4"]
HELD_OUT_FAULTS = ["F5", "F6a", "F6b"]

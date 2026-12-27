"""S2: deterministic reliability rule.

Invalid or stale readings are hard failures; jumps and physical residuals lower the
score gradually. Grid meters have no residual check because site load is unpredictable.
"""

from __future__ import annotations

import numpy as np

from .features import STALENESS_ALARM_STEPS

RESIDUAL_DEADBAND = 1.5
RESIDUAL_WEIGHT = 0.6
RESIDUAL_EXCLUDED_CHANNELS = {1, 2}


def alarms(feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid, stale) flags per channel."""
    valid = feats[:, 0] > 0.5
    stale = (feats[:, 1] * 96.0) >= STALENESS_ALARM_STEPS
    return valid, stale


def rule_reliability(feats: np.ndarray) -> np.ndarray:
    """Map (8 channels, 6 features) to a reliability score in [0, 1] per channel."""
    valid, stale = alarms(feats)
    jump_ratio = feats[:, 3] * 2.0
    residual_ratio = np.maximum(feats[:, 4], feats[:, 5]) * 5.0
    residual_ratio[[1, 2]] = 0.0
    residual_excess = np.clip((residual_ratio - RESIDUAL_DEADBAND) / RESIDUAL_DEADBAND, 0.0, 1.0)
    jump_excess = np.clip(jump_ratio - 1.0, 0.0, 1.0)
    excess = np.maximum(jump_excess, RESIDUAL_WEIGHT * residual_excess)
    reliability = 1.0 - 0.5 * excess
    reliability = np.where(stale, 0.1, reliability)
    reliability = np.where(~valid, 0.0, reliability)
    return reliability

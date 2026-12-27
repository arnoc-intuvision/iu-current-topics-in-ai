"""B0: rule-based baseline controller."""

from __future__ import annotations

import numpy as np


class B0Policy:
    """Discharge in peak hours or above the demand peak; charge off-peak below it."""

    def __init__(self, max_power_kw: float):
        self.max_power_kw = max_power_kw

    def action(self, env) -> float:
        pos = env.pos
        slot = env.slots[pos]
        net_import_kw = env.load_kw[pos] - env.pv_kw[pos]
        charge_headroom_kw, discharge_headroom_kw = env.battery.headrooms(env.dt_h)
        peak_limit_kw = max(env._running_peak_kw, env._initial_peak_kw)

        power_kw = 0.0
        if slot == "p" and discharge_headroom_kw > 0 and net_import_kw > 0:
            power_kw = min(discharge_headroom_kw, net_import_kw)
        elif net_import_kw > peak_limit_kw > 0 and discharge_headroom_kw > 0:
            power_kw = min(discharge_headroom_kw, net_import_kw - peak_limit_kw)
        elif slot == "o" and charge_headroom_kw > 0 and env.battery.soc < 0.95:
            headroom_to_peak = peak_limit_kw - net_import_kw if peak_limit_kw > 0 else charge_headroom_kw
            if headroom_to_peak > 0:
                power_kw = -min(charge_headroom_kw, headroom_to_peak)

        action = float(np.clip(power_kw / self.max_power_kw, -1.0, 1.0))
        return np.array([action], dtype=np.float64)

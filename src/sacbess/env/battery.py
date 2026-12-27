"""Battery model: state of charge, efficiency and power limits."""

from __future__ import annotations

from .config import BatteryConfig


class Battery:
    def __init__(self, config: BatteryConfig):
        self.cfg = config
        self.soc = config.min_soc

    def reset(self, soc: float) -> None:
        self.soc = float(min(max(soc, self.cfg.min_soc), self.cfg.max_soc))

    def headrooms(self, dt_h: float = 0.25) -> tuple[float, float]:
        """Maximum (charge, discharge) power in kW available for the next step."""
        cfg = self.cfg
        charge_kw = min(
            cfg.max_power_kw,
            (cfg.capacity_kwh * (cfg.max_soc - self.soc)) / (dt_h * cfg.one_way_efficiency),
        )
        discharge_kw = min(
            cfg.max_power_kw,
            (cfg.capacity_kwh * (self.soc - cfg.min_soc)) * cfg.one_way_efficiency / dt_h,
        )
        return max(charge_kw, 0.0), max(discharge_kw, 0.0)

    def step(self, power_kw: float, dt_h: float = 0.25) -> tuple[float, float, float]:
        """Positive power discharges, negative charges. Returns (applied, charge, discharge) in kW."""
        cfg = self.cfg
        charge_headroom_kw, discharge_headroom_kw = self.headrooms(dt_h)
        applied_kw = max(-charge_headroom_kw, min(discharge_headroom_kw, power_kw))
        if applied_kw < 0:
            energy_in_kwh = -applied_kw * dt_h
            self.soc += energy_in_kwh * cfg.one_way_efficiency / cfg.capacity_kwh
        else:
            energy_out_kwh = applied_kw * dt_h
            self.soc -= energy_out_kwh / cfg.one_way_efficiency / cfg.capacity_kwh
        self.soc = min(max(self.soc, cfg.min_soc), cfg.max_soc)
        charge_kw = max(-applied_kw, 0.0)
        discharge_kw = max(applied_kw, 0.0)
        return applied_kw, charge_kw, discharge_kw

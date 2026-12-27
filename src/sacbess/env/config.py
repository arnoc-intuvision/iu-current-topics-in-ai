"""Environment configuration; study values are in configs/env.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BatteryConfig:
    capacity_kwh: float = 500.0
    max_power_kw: float = 250.0
    round_trip_efficiency: float = 0.90
    reserve_frac: float = 0.2
    min_soc: float = 0.2
    max_soc: float = 1.0

    @property
    def one_way_efficiency(self) -> float:
        return self.round_trip_efficiency**0.5


@dataclass
class EnvConfig:
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    dt_h: float = 0.25
    episode_steps: int = 672
    demand_charge_rate_zar_per_kw: float = 150.0
    export_credit_zar_per_kwh: float = 0.0
    reward_scale: float = 1e-2
    initial_soc_range: tuple[float, float] = (0.4, 1.0)
    # Limit charging so that it cannot set a new demand peak
    charge_guard: bool = False
    guard_margin_kw: float = 5.0
    # Potential-based reward shaping on the value of stored energy
    shaping_lambda_zar_per_kwh: float = 0.0
    shaping_gamma: float = 0.99

    @classmethod
    def from_dict(cls, values: dict) -> EnvConfig:
        values = dict(values)
        battery = BatteryConfig(**values.pop("battery", {}))
        if "initial_soc_range" in values and isinstance(values["initial_soc_range"], list):
            values["initial_soc_range"] = tuple(values["initial_soc_range"])
        return cls(battery=battery, **values)

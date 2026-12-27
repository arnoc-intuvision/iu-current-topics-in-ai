"""Converts the raw VCOM export into the cleaned 15-minute canonical dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .channels import RAW_CHANNEL_BOUNDS

REGISTER_COLUMNS = {
    "pm0_a": "pm0_a_grid_active_energy_import",
    "pm0_b": "pm0_b_grid_active_energy_import",
    "pm1": "pm1_solar_active_energy_export",
}

IRRADIANCE_COLUMNS = [
    "irr1_sensor_poa_irradiance",
    "irr2_sensor_poa_irradiance",
    "vcom_satellite_poa_irradiance",
]
TEMP_COLUMNS = [
    "irr1_sensor_temperature",
    "irr2_sensor_temperature",
]

DT_H = 0.25
FORECAST_HORIZON_STEPS = [4, 12, 24]
FORECAST_QUANTILE = 0.90
FORECAST_MIN_SAMPLES = 4
DAYLIGHT_THRESHOLD_WM2 = 50.0


def _month_numbers(spec: str) -> list[int]:
    """Expand "Jun-Aug" to [6, 7, 8]."""
    name_to_num = {
        "Jan": 1,
        "Feb": 2,
        "Mar": 3,
        "Apr": 4,
        "May": 5,
        "Jun": 6,
        "Jul": 7,
        "Aug": 8,
        "Sep": 9,
        "Oct": 10,
        "Nov": 11,
        "Dec": 12,
    }
    parts = spec.split("-")
    if len(parts) == 2:
        first, last = name_to_num[parts[0]], name_to_num[parts[1]]
        if first <= last:
            return list(range(first, last + 1))
        return list(range(first, 13)) + list(range(1, last + 1))
    return [name_to_num[parts[0]]]


def load_tariff(tou_csv: Path, rates_csv: Path):
    """Return rate per (season, slot), season per month and slot per (day type, hour)."""
    tou = pd.read_csv(tou_csv)
    rates = pd.read_csv(rates_csv)
    rate_map = {(row.season, row.tou_slot): float(row.rate_c_per_kwh) / 100.0 for row in rates.itertuples()}
    season_map = {}
    for row in rates.itertuples():
        for month in _month_numbers(row.months):
            season_map[month] = row.season
    rows = []
    for period in tou.itertuples():
        for hour in range(period.hour_start, period.hour_end):
            rows.append({"day_type": period.day_type, "hour": hour, "slot": period.tou_time_slot})
    hour_slot = pd.DataFrame(rows).drop_duplicates(["day_type", "hour"])
    slot_lookup = {(row.day_type, row.hour): row.slot for row in hour_slot.itertuples()}
    return rate_map, season_map, slot_lookup


def tariff_series(index: pd.DatetimeIndex, tou_csv: Path, rates_csv: Path):
    """Tariff in ZAR/kWh and time-of-use slot for every timestamp."""
    rate_map, season_map, slot_lookup = load_tariff(tou_csv, rates_csv)
    day_of_week = index.dayofweek.to_numpy()
    day_type = np.where(day_of_week <= 4, "weekday", np.where(day_of_week == 5, "saturday", "sunday"))
    slots = np.array([slot_lookup[(day, hour)] for day, hour in zip(day_type, index.hour)])
    rates_zar = np.array([rate_map[(season_map[month], slot)] for month, slot in zip(index.month, slots)])
    return rates_zar, slots


def clean_registers(df: pd.DataFrame):
    """Replace out-of-range readings by interpolation and count them for the audit."""
    out = {}
    audit = {}
    for name, col in REGISTER_COLUMNS.items():
        raw = df[col].astype(float)
        bound = RAW_CHANNEL_BOUNDS[name]
        bad = (raw > bound) | (raw < 0) | raw.isna()
        audit[name] = {
            "register": col,
            "interval_kwh_bound": bound,
            "null_intervals": int(raw.isna().sum()),
            "spike_or_negative_intervals": int(((raw > bound) | (raw < 0)).sum()),
            "max_clean_kwh_per_interval": float(raw.where(~bad).max()),
        }
        cleaned = raw.where(~bad).interpolate(method="time").bfill().ffill()
        out[name] = cleaned / DT_H
    for col in IRRADIANCE_COLUMNS:
        series = df[col].astype(float)
        series = series.where((series >= 0) & (series <= 1500))
        audit[col] = {"out_of_range_or_null": int(series.isna().sum() - df[col].isna().sum())}
        out[col] = series.interpolate(method="time").bfill().ffill()
    for col in TEMP_COLUMNS:
        series = df[col].astype(float)
        series = series.where((series >= -40) & (series <= 100))
        out[col] = series.interpolate(method="time").bfill().ffill()
    return pd.DataFrame(out), audit


def forecast_block(index: pd.DatetimeIndex, pm1_kw: np.ndarray, sat: np.ndarray):
    """PV forecast 1, 3 and 6 hours ahead, using only data from before the current day.

    Forecast = 90th-percentile irradiance for that month and hour x historical PV yield per irradiance.
    """
    n = len(index)
    day_id = (index.normalize() - index.normalize()[0]).days.to_numpy()
    n_days = int(day_id[-1]) + 1
    daylight = sat > DAYLIGHT_THRESHOLD_WM2
    pv_cum = np.concatenate(([0.0], np.cumsum(np.where(daylight, pm1_kw, 0.0))))
    sat_cum = np.concatenate(([0.0], np.cumsum(np.where(daylight, sat, 0.0))))
    day_last_row = np.zeros(n_days, dtype=int)
    for day in range(n_days):
        day_last_row[day] = np.searchsorted(day_id, day, side="right") - 1
    pv_per_irradiance = np.zeros(n_days + 1)
    for day in range(1, n_days + 1):
        end = day_last_row[day - 1] + 1
        pv_per_irradiance[day] = pv_cum[end] / sat_cum[end] if sat_cum[end] > 0 else 0.0

    month = index.month.to_numpy()
    hour = index.hour.to_numpy()
    month_hour = (month - 1) * 24 + hour
    quantile_history = {}
    for key in np.unique(month_hour):
        rows = np.flatnonzero(month_hour == key)
        values = sat[rows]
        expanding_quantiles = []
        for k in range(len(rows)):
            expanding_quantiles.append(np.quantile(values[: k + 1], FORECAST_QUANTILE))
        quantile_history[key] = (day_id[rows], np.array(expanding_quantiles))

    forecast = np.zeros((n, len(FORECAST_HORIZON_STEPS)))
    for column, horizon in enumerate(FORECAST_HORIZON_STEPS):
        target_rows = np.minimum(np.arange(n) + horizon, n - 1)
        target_keys = month_hour[target_rows]
        for i in range(n):
            today = day_id[i]
            history_days, history_quantiles = quantile_history[target_keys[i]]
            n_prior = int(np.searchsorted(history_days, today, side="left"))
            if n_prior >= FORECAST_MIN_SAMPLES:
                expected_irradiance = history_quantiles[n_prior - 1]
            else:
                n_prior_rows = int(np.searchsorted(day_id, today, side="left"))
                expected_irradiance = np.quantile(sat[:n_prior_rows], FORECAST_QUANTILE) if n_prior_rows >= 24 else 0.0
            forecast[i, column] = expected_irradiance * pv_per_irradiance[today]
    return forecast


def month_to_date_peak(index: pd.DatetimeIndex, load_kw: np.ndarray) -> np.ndarray:
    """Highest 30-minute load so far in the month, before each step."""
    n = len(index)
    window_kw = np.zeros(n)
    window_mean = (load_kw[0:-1:2] + load_kw[1::2]) / 2.0
    window_kw[0:-1:2] = window_mean
    window_kw[1::2] = window_mean
    peak = np.zeros(n)
    year_month = index.year.to_numpy() * 100 + index.month.to_numpy()
    for month in np.unique(year_month):
        month_rows = np.flatnonzero(year_month == month)
        running = np.maximum.accumulate(window_kw[month_rows])
        peak[month_rows[0]] = 0.0
        peak[month_rows[1:]] = running[:-1]
    return peak


def _longest_run_hours(flags: np.ndarray) -> float:
    """Length of the longest run of True flags, in hours."""
    if not flags.any():
        return 0.0
    padded = np.concatenate(([0], flags.astype(int), [0]))
    changes = np.flatnonzero(np.diff(padded))
    starts, ends = changes[0::2], changes[1::2]
    return float((ends - starts).max() * DT_H)


def build_canonical(vcom_csv: Path, tou_csv: Path, rates_csv: Path, out_dir: Path) -> dict:
    """Write canonical.parquet and audit_summary.json; returns the audit."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(vcom_csv, parse_dates=["entry_time"]).set_index("entry_time").sort_index()
    expected_index = pd.date_range(raw.index.min(), raw.index.max(), freq="15min")
    assert len(expected_index) == len(raw) and not raw.index.duplicated().any(), "index not 15-min complete"

    registers, audit = clean_registers(raw)
    pm1_kw = registers["pm1"].to_numpy()
    pm0_a_kw = registers["pm0_a"].to_numpy()
    pm0_b_kw = registers["pm0_b"].to_numpy()
    load_kw = pm0_a_kw + pm0_b_kw + pm1_kw
    sat = registers["vcom_satellite_poa_irradiance"].to_numpy()
    forecast = forecast_block(raw.index, pm1_kw, sat)
    rates_zar, slots = tariff_series(raw.index, Path(tou_csv), Path(rates_csv))
    islanded = (raw["ppc_generator_run_status"].fillna(0.0) > 0).to_numpy().astype(bool)
    month_peak = month_to_date_peak(raw.index, load_kw)

    canonical = pd.DataFrame(
        {
            "pm1_kw": pm1_kw,
            "pm0_a_kw": pm0_a_kw,
            "pm0_b_kw": pm0_b_kw,
            "irr1_wm2": registers["irr1_sensor_poa_irradiance"].to_numpy(),
            "irr2_wm2": registers["irr2_sensor_poa_irradiance"].to_numpy(),
            "irr1_temp_c": registers["irr1_sensor_temperature"].to_numpy(),
            "irr2_temp_c": registers["irr2_sensor_temperature"].to_numpy(),
            "sat_gti_wm2": sat,
            "fcst_pv_t1h_kw": forecast[:, 0],
            "fcst_pv_t3h_kw": forecast[:, 1],
            "fcst_pv_t6h_kw": forecast[:, 2],
            "load_kw_true": load_kw,
            "pv_kw_true": pm1_kw,
            "tariff_zar_kwh": rates_zar,
            "tou_slot": slots,
            "islanded": islanded,
            "month_to_date_peak_kw": month_peak,
        },
        index=raw.index,
    )
    canonical.index.name = "ts_sast"
    canonical.to_parquet(out_dir / "canonical.parquet")

    audit["index"] = {
        "start": str(raw.index.min()),
        "end": str(raw.index.max()),
        "rows": len(raw),
        "resolution_min": 15,
        "timezone": "SAST (UTC+2, no DST); solar-noon check: satellite POA peaks hour 12",
    }
    audit["islanded"] = {
        "steps": int(islanded.sum()),
        "runs": int((islanded & ~np.concatenate(([False], islanded[:-1]))).sum()),
        "longest_hours": _longest_run_hours(islanded),
    }
    audit["true_series"] = {
        "load_kw": {
            "mean": float(load_kw.mean()),
            "max": float(load_kw.max()),
            "max_30min_demand_kw": float(np.max((load_kw[:-1:2] + load_kw[1::2]) / 2.0)),
        },
        "pv_kw": {"mean": float(pm1_kw.mean()), "max": float(pm1_kw.max())},
    }
    with open(out_dir / "audit_summary.json", "w") as file:
        json.dump(audit, file, indent=2)
    return audit

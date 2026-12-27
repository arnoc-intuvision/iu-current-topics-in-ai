"""Train/validation/test split by week, valid episode starts and observation scaler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..env.config import EnvConfig

EMBARGO_STEPS_DEFAULT = 96


def build_splits(
    canonical: pd.DataFrame,
    embargo_steps: int = EMBARGO_STEPS_DEFAULT,
    seed: int = 0,
) -> pd.DataFrame:
    """Per month, hold out one validation and one test week; embargo the hours around them."""
    idx = canonical.index
    week_starts = pd.date_range(idx.min().normalize() - pd.Timedelta(days=idx.min().weekday()), idx.max(), freq="W-MON")
    rows = []
    for week_start in week_starts:
        week_end = week_start + pd.Timedelta(days=7)
        in_range = (idx >= week_start) & (idx < week_end)
        if in_range.sum() != 672:
            continue
        month_of_week = (week_start + pd.Timedelta(days=3)).month
        year_of_week = (week_start + pd.Timedelta(days=3)).year
        rows.append({"week_start": week_start, "week_end": week_end, "month": month_of_week, "year": year_of_week})
    weeks = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    split_of_week = {}
    for _, month_weeks in weeks.groupby(["year", "month"]):
        candidates = month_weeks.index.to_list()
        held = list(rng.choice(candidates, size=min(2, len(candidates)), replace=False))
        if held:
            split_of_week[held[0]] = "val"
        if len(held) > 1:
            split_of_week[held[1]] = "test"
    weeks["split"] = [split_of_week.get(i, "train") for i in weeks.index]

    n = len(idx)
    held_mask = np.zeros(n, dtype=bool)
    for i, row in weeks.iterrows():
        if row["split"] == "train":
            continue
        first_row = idx.searchsorted(row["week_start"])
        end_row = idx.searchsorted(row["week_end"])
        held_mask[max(0, first_row - embargo_steps) : min(n, end_row + embargo_steps)] = True
    weeks["embargoed_train_rows"] = int(held_mask.sum())
    weeks.attrs["held_mask"] = held_mask
    return weeks


def row_split_mask(canonical: pd.DataFrame, weeks: pd.DataFrame, split: str) -> np.ndarray:
    """Boolean mask of the rows that belong to a split."""
    n = len(canonical)
    mask = np.zeros(n, dtype=bool)
    for _, row in weeks.iterrows():
        if row["split"] != split:
            continue
        first_row = canonical.index.searchsorted(row["week_start"])
        end_row = canonical.index.searchsorted(row["week_end"])
        mask[first_row:end_row] = True
    if split == "train":
        mask &= ~weeks.attrs["held_mask"]
    return mask


def build_episode_starts(
    canonical: pd.DataFrame,
    weeks: pd.DataFrame,
    episode_steps: int = 672,
    embargo_steps: int = EMBARGO_STEPS_DEFAULT,
) -> pd.DataFrame:
    """Start rows whose full episode stays inside one split and avoids islanded periods."""
    islanded = canonical["islanded"].to_numpy()
    n = len(canonical)
    idx = canonical.index
    other_split_rows = {}
    for split, other in [("val", "test"), ("test", "val")]:
        other_mask = np.zeros(n, dtype=bool)
        for _, row in weeks.iterrows():
            if row["split"] == other:
                first_row = idx.searchsorted(row["week_start"])
                end_row = idx.searchsorted(row["week_end"])
                other_mask[first_row:end_row] = True
        other_split_rows[split] = other_mask

    entries = []
    for split in ["train", "val", "test"]:
        mask = np.zeros(n, dtype=bool)
        for _, row in weeks.iterrows():
            if row["split"] != split:
                continue
            first_row = idx.searchsorted(row["week_start"])
            end_row = idx.searchsorted(row["week_end"])
            if split == "train":
                mask[first_row:end_row] = True
            else:
                zone_start = max(0, first_row - embargo_steps)
                zone_end = min(n, end_row + embargo_steps)
                zone = np.zeros(n, dtype=bool)
                zone[zone_start:zone_end] = True
                zone &= ~other_split_rows[split]
                mask |= zone
        if split == "train":
            mask &= ~weeks.attrs["held_mask"]
        mask &= ~islanded
        blocked_count = np.concatenate(([0], np.cumsum(~mask)))
        is_valid_start = np.array(
            [blocked_count[i + episode_steps] - blocked_count[i] == 0 for i in range(n - episode_steps)]
        )
        for start in np.flatnonzero(is_valid_start):
            entries.append({"split": split, "start_idx": int(start)})
    return pd.DataFrame(entries)


def fit_scaler(canonical: pd.DataFrame, weeks: pd.DataFrame, config: EnvConfig):
    """Min-max limits per channel, fitted on training rows only."""
    from ..data.channels import CHARGE_HEADROOM_IDX, DISCHARGE_HEADROOM_IDX, EXPOSURE_IDX, SOC_IDX

    train_mask = row_split_mask(canonical, weeks, "train")
    data_channels = [
        "pm1_kw",
        "pm0_a_kw",
        "pm0_b_kw",
        "irr1_wm2",
        "irr2_wm2",
        "irr1_temp_c",
        "irr2_temp_c",
        "sat_gti_wm2",
        "fcst_pv_t1h_kw",
        "fcst_pv_t3h_kw",
        "fcst_pv_t6h_kw",
        "tariff_zar_kwh",
    ]
    train_rows = canonical.loc[train_mask, data_channels]
    channel_min = train_rows.min().to_numpy(dtype=float)
    channel_max = train_rows.max().to_numpy(dtype=float)
    fixed_ranges = {
        EXPOSURE_IDX[0]: (0.0, 1200.0),
        SOC_IDX[0]: (0.0, 1.0),
        CHARGE_HEADROOM_IDX[0]: (0.0, config.battery.max_power_kw),
        DISCHARGE_HEADROOM_IDX[0]: (0.0, config.battery.max_power_kw),
    }
    obs_lo = np.concatenate([channel_min, [fixed_ranges[i][0] for i in sorted(fixed_ranges)]])
    obs_hi = np.concatenate([channel_max, [fixed_ranges[i][1] for i in sorted(fixed_ranges)]])
    return obs_lo, obs_hi


def save_artifacts(
    canonical: pd.DataFrame,
    weeks: pd.DataFrame,
    starts: pd.DataFrame,
    obs_lo: np.ndarray,
    obs_hi: np.ndarray,
    out_dir: Path,
):
    """Write splits.csv, episode_starts.parquet and scaler.npz."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weeks.drop(columns=["embargoed_train_rows"]).assign(
        week_start=lambda d: d.week_start.astype(str),
        week_end=lambda d: d.week_end.astype(str),
    ).to_csv(out_dir / "splits.csv", index=False)
    starts.to_parquet(out_dir / "episode_starts.parquet", index=False)
    np.savez(out_dir / "scaler.npz", obs_lo=obs_lo, obs_hi=obs_hi)

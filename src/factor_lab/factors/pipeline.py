from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from factor_lab.factors.alt_data import load_alt_data_csv, merge_alt_features
from factor_lab.factors.earnings import earnings_car_factor
from factor_lab.factors.fundamentals import (
    attach_fundamentals_to_daily,
    quarterly_value_quality,
    value_quality_composite,
)
from factor_lab.factors.momentum import (
    inverse_vol_factor,
    momentum_12_1,
    short_term_reversal,
)
from factor_lab.factors.preprocess import cross_section_zscore, winsorize_cs
from factor_lab.settings import AppConfig


def list_factor_z_columns(daily_factors: pd.DataFrame) -> list[str]:
    return sorted([c for c in daily_factors.columns if c.endswith("_z")])


FACTOR_OUTPUT_COLS = [
    "mom_12_1_z",
    "mean_reversion_z",
    "inv_vol_z",
    "earnings_car_z",
    "value_quality_z",
]


def build_daily_factor_table(
    prices: pd.DataFrame,
    fundamentals_long: pd.DataFrame,
    earnings: pd.DataFrame,
    cfg: AppConfig,
) -> pd.DataFrame:
    fcfg = cfg.factors
    dcfg = cfg.data
    px = momentum_12_1(
        prices,
        lookback_long=fcfg.momentum_lookback_long,
        skip_recent=fcfg.momentum_skip_recent,
    )
    px = short_term_reversal(px, lookback=fcfg.reversal_lookback)
    px = inverse_vol_factor(px, lookback=fcfg.vol_lookback)
    if dcfg.skip_earnings_car:
        px["earnings_car"] = np.nan
    else:
        px = earnings_car_factor(
            px,
            earnings,
            pre=dcfg.earnings_window_pre,
            post=dcfg.earnings_window_post,
        )
    q = quarterly_value_quality(fundamentals_long, lag_days=dcfg.fundamentals_lag_days)
    px = attach_fundamentals_to_daily(px, q)
    px = value_quality_composite(px)
    if fcfg.alt_data_csv:
        alt = load_alt_data_csv(fcfg.alt_data_csv)
        px = merge_alt_features(px, alt, prefix="alt_")
        alt_feats = [c for c in alt.columns if c not in {"date", "ticker"}]
        alt_z_cols = [f"alt_{c}" for c in alt_feats]
    else:
        alt_z_cols = []

    w = fcfg.winsor_std
    px["mom_12_1_w"] = winsorize_cs(px, "mom_12_1", w, date_col="date")
    px["mean_reversion_w"] = winsorize_cs(px, "mean_reversion", w, date_col="date")
    px["inv_vol_w"] = winsorize_cs(px, "inv_vol", w, date_col="date")
    px["earnings_car_w"] = winsorize_cs(px, "earnings_car", w, date_col="date")
    px["value_quality_w"] = winsorize_cs(px, "value_quality", w, date_col="date")

    px["mom_12_1_z"] = cross_section_zscore(px, "mom_12_1_w", date_col="date")
    px["mean_reversion_z"] = cross_section_zscore(px, "mean_reversion_w", date_col="date")
    px["inv_vol_z"] = cross_section_zscore(px, "inv_vol_w", date_col="date")
    px["earnings_car_z"] = cross_section_zscore(px, "earnings_car_w", date_col="date")
    px["value_quality_z"] = cross_section_zscore(px, "value_quality_w", date_col="date")

    for c in alt_z_cols:
        wcol = f"{c}_w"
        zcol = f"{c}_z"
        px[wcol] = winsorize_cs(px, c, w, date_col="date")
        px[zcol] = cross_section_zscore(px, wcol, date_col="date")
    return px


def snapshot_factors_on_dates(
    daily_factors: pd.DataFrame,
    dates: Iterable[pd.Timestamp],
    *,
    factor_cols: list[str] | None = None,
) -> pd.DataFrame:
    ds = pd.DatetimeIndex(list(dates)).normalize()
    if factor_cols is None:
        factor_cols = [c for c in daily_factors.columns if c.endswith("_z")]
    cols = ["date", "ticker", *factor_cols]
    snap = daily_factors[daily_factors["date"].isin(ds)]
    return snap[cols]

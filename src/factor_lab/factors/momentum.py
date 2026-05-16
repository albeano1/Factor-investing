from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_12_1(
    prices: pd.DataFrame,
    *,
    lookback_long: int,
    skip_recent: int,
) -> pd.DataFrame:
    px = prices.sort_values(["ticker", "date"]).copy()
    c = px.groupby("ticker")["close"]
    px["c_l"] = c.shift(lookback_long)
    px["c_s"] = c.shift(skip_recent)
    px["mom_12_1"] = px["c_s"] / px["c_l"] - 1.0
    return px


def short_term_reversal(prices: pd.DataFrame, *, lookback: int) -> pd.DataFrame:
    px = prices.sort_values(["ticker", "date"]).copy()
    px["rev_1m"] = px.groupby("ticker")["close"].pct_change(lookback)
    px["mean_reversion"] = -px["rev_1m"]
    return px


def realized_vol(prices: pd.DataFrame, *, lookback: int) -> pd.DataFrame:
    px = prices.sort_values(["ticker", "date"]).copy()
    r = px.groupby("ticker")["ret_1d"]
    var = r.transform(lambda s: s.rolling(lookback, min_periods=max(5, lookback // 3)).var())
    px["realized_vol"] = np.sqrt(var) * np.sqrt(252.0)
    return px


def inverse_vol_factor(prices: pd.DataFrame, *, lookback: int) -> pd.DataFrame:
    px = realized_vol(prices, lookback=lookback)
    px["inv_vol"] = -px["realized_vol"]
    return px

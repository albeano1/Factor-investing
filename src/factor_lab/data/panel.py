from __future__ import annotations

import pandas as pd

from factor_lab.universe.membership import expand_membership_to_rebalances


def apply_membership(
    prices: pd.DataFrame,
    membership: pd.DataFrame | None,
    *,
    rebalance_dates: pd.DatetimeIndex,
    absent_ticker_default_in: bool = True,
) -> pd.DataFrame:
    """Filter price rows using a point-in-time style membership panel.

    Raw `membership` may be sparse in time; it is expanded to every rebalance date per ticker via
    backward `merge_asof` (last known status). Each trading day then uses the latest rebalance
    status at or before that day.

    membership columns: date, ticker, in_universe
    """
    if membership is None or membership.empty:
        return prices
    tickers = sorted(prices["ticker"].astype(str).str.upper().unique())
    m_exp = expand_membership_to_rebalances(
        membership,
        rebalance_dates,
        tickers,
        absent_ticker_default_in=absent_ticker_default_in,
    )
    price_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    rb = pd.DatetimeIndex(sorted(rebalance_dates.normalize()))
    elig_rows: list[pd.DataFrame] = []
    for dt in price_dates:
        last_rb = rb[rb <= dt.normalize()]
        if len(last_rb) == 0:
            continue
        d0 = last_rb.max()
        sub = m_exp[(m_exp["date"] == d0) & m_exp["in_universe"]][["ticker"]]
        if sub.empty:
            continue
        day_px = prices[prices["date"] == dt]
        elig_rows.append(day_px.merge(sub, on="ticker", how="inner"))
    if not elig_rows:
        return prices.iloc[0:0]
    return pd.concat(elig_rows, ignore_index=True).sort_values(["ticker", "date"])


def trading_calendar_from_prices(prices: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(prices["date"].unique()))


def month_end_rebalance_dates(
    cal: pd.DatetimeIndex,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str = "ME",
) -> pd.DatetimeIndex:
    ser = pd.Series(index=cal, data=cal)
    month_ends = ser.resample(freq).max().dropna()
    month_ends = month_ends[(month_ends >= start) & (month_ends <= end)]
    return pd.DatetimeIndex(month_ends.values)


def forward_return(
    prices: pd.DataFrame,
    horizon: int,
) -> pd.DataFrame:
    """Attach fwd_ret_h for each (date,ticker) using close-based cumulative return over next h days."""
    px = prices.sort_values(["ticker", "date"]).copy()
    fwd_close = px.groupby("ticker")["close"].shift(-horizon)
    px[f"fwd_ret_{horizon}"] = fwd_close / px["close"] - 1.0
    return px


def attach_forward_returns(prices: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    px = prices.sort_values(["ticker", "date"]).copy()
    for h in horizons:
        fwd_close = px.groupby("ticker")["close"].shift(-h)
        px[f"fwd_ret_{h}"] = fwd_close / px["close"] - 1.0
    return px


def market_return_series(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight cross-sectional daily return (rough market proxy)."""
    d = prices.dropna(subset=["ret_1d"]).groupby("date")["ret_1d"].mean()
    return d.sort_index()


def cumulative_abnormal_return_window(
    prices: pd.DataFrame,
    earnings: pd.DataFrame,
    *,
    pre: int,
    post: int,
) -> pd.DataFrame:
    """For each earnings row, compute CAR using daily excess returns vs equal-weight market."""
    if earnings is None or earnings.empty:
        return pd.DataFrame(columns=["ticker", "earn_date", "car"])
    mkt = market_return_series(prices)
    px = prices.sort_values(["ticker", "date"]).copy()
    px["mkt"] = px["date"].map(mkt)
    px["excess"] = px["ret_1d"] - px["mkt"]
    cal = trading_calendar_from_prices(px)
    cal_map = {d: i for i, d in enumerate(cal)}
    rows: list[dict] = []
    for _, row in earnings.iterrows():
        sym = row["ticker"]
        ed = pd.Timestamp(row["date"]).normalize()
        if ed not in cal_map:
            continue
        i0 = cal_map[ed]
        i_s = max(0, i0 - pre)
        i_e = min(len(cal) - 1, i0 + post)
        win_dates = cal[i_s : i_e + 1]
        sub = px[(px["ticker"] == sym) & px["date"].isin(win_dates)]
        if sub.empty:
            continue
        car = float(np.nansum(sub["excess"].to_numpy()))
        rows.append({"ticker": sym, "earn_date": ed, "car": car})
    return pd.DataFrame(rows)

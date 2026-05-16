from __future__ import annotations

import pandas as pd

from factor_lab.data.panel import cumulative_abnormal_return_window


def earnings_car_factor(
    prices: pd.DataFrame,
    earnings: pd.DataFrame,
    *,
    pre: int,
    post: int,
) -> pd.DataFrame:
    cars = cumulative_abnormal_return_window(prices, earnings, pre=pre, post=post)
    px = prices.sort_values(["ticker", "date"]).copy()
    if cars.empty:
        px["earnings_car"] = pd.NA
        return px
    cars = cars.sort_values(["ticker", "earn_date"])
    out_parts: list[pd.DataFrame] = []
    for sym, g in px.groupby("ticker"):
        ce = cars[cars["ticker"] == sym].sort_values("earn_date")
        g2 = g.sort_values("date").copy()
        if ce.empty:
            g2["earnings_car"] = pd.NA
            out_parts.append(g2)
            continue
        ce2 = ce.rename(columns={"earn_date": "earn_date_anchor"})[["earn_date_anchor", "car"]]
        g2 = pd.merge_asof(
            g2,
            ce2,
            left_on="date",
            right_on="earn_date_anchor",
            direction="backward",
        )
        g2["earnings_car"] = g2["car"]
        g2 = g2.drop(columns=["earn_date_anchor", "car"], errors="ignore")
        out_parts.append(g2)
    return pd.concat(out_parts, ignore_index=True).sort_values(["ticker", "date"])

from __future__ import annotations

import numpy as np
import pandas as pd


def _last_match(df: pd.DataFrame, pattern: str) -> pd.Series:
    m = df["field"].astype(str).str.lower().str.contains(pattern, na=False)
    sub = df.loc[m, ["period_end", "value"]].dropna()
    if sub.empty:
        return pd.Series(dtype=float)
    return sub.groupby("period_end")["value"].last()


def quarterly_value_quality(
    fundamentals_long: pd.DataFrame,
    *,
    lag_days: int,
) -> pd.DataFrame:
    """Quarterly fundamentals known after avail_date = period_end + lag_days."""
    if fundamentals_long is None or fundamentals_long.empty:
        return pd.DataFrame(
            columns=["period_end", "avail_date", "ticker", "roe", "ni_margin", "accruals"]
        )
    out_rows: list[dict] = []
    for sym, g in fundamentals_long.groupby("ticker"):
        g = g.copy()
        g["period_end"] = pd.to_datetime(g["period_end"]).dt.normalize()
        pe_list = sorted(g["period_end"].dropna().unique())
        ni_s = _last_match(g, "net income")
        eq_s = _last_match(g, "stockholder equity")
        rev_s = _last_match(g, "total revenue")
        assets_s = _last_match(g, "total assets")
        cash_s = _last_match(g, "cash")
        cur_liab_s = _last_match(g, "current liabilities")
        for pe in pe_list:
            ni = float(ni_s.get(pe, np.nan))
            eq = float(eq_s.get(pe, np.nan))
            rev = float(rev_s.get(pe, np.nan))
            assets = float(assets_s.get(pe, np.nan))
            cash = float(cash_s.get(pe, np.nan))
            cur_liab = float(cur_liab_s.get(pe, np.nan))
            roe = ni / eq if np.isfinite(eq) and eq != 0 else np.nan
            margin = ni / rev if np.isfinite(rev) and rev != 0 else np.nan
            accrual = (ni - cash) / assets if np.isfinite(assets) and assets != 0 else np.nan
            avail = pd.Timestamp(pe) + pd.Timedelta(days=lag_days)
            out_rows.append(
                {
                    "period_end": pe,
                    "avail_date": avail,
                    "ticker": sym,
                    "roe": roe,
                    "ni_margin": margin,
                    "accruals": accrual,
                }
            )
    if not out_rows:
        return pd.DataFrame(
            columns=["period_end", "avail_date", "ticker", "roe", "ni_margin", "accruals"]
        )
    return pd.DataFrame(out_rows).sort_values(["ticker", "avail_date"])


def attach_fundamentals_to_daily(
    daily_px: pd.DataFrame,
    quarterly_panel: pd.DataFrame,
) -> pd.DataFrame:
    if quarterly_panel is None or quarterly_panel.empty:
        d = daily_px.sort_values(["ticker", "date"]).copy()
        for c in ["roe", "ni_margin", "accruals"]:
            d[c] = np.nan
        return d
    parts: list[pd.DataFrame] = []
    for sym, g in daily_px.groupby("ticker"):
        fq = quarterly_panel[quarterly_panel["ticker"] == sym].sort_values("avail_date")
        g2 = g.sort_values("date").copy()
        if fq.empty:
            for c in ["roe", "ni_margin", "accruals"]:
                g2[c] = np.nan
            parts.append(g2)
            continue
        g2 = pd.merge_asof(
            g2,
            fq.drop(columns=["ticker"], errors="ignore").rename(
                columns={"avail_date": "avail_date_anchor"}
            ),
            left_on="date",
            right_on="avail_date_anchor",
            direction="backward",
        )
        g2 = g2.drop(columns=["avail_date_anchor"], errors="ignore")
        parts.append(g2)
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"])


def value_quality_composite(daily_with_fund: pd.DataFrame) -> pd.DataFrame:
    d = daily_with_fund.copy()

    def _pct_rank_cs(col: str) -> pd.Series:
        return d.groupby("date")[col].rank(pct=True)

    d["quality"] = (
        _pct_rank_cs("roe").fillna(0.5)
        + _pct_rank_cs("ni_margin").fillna(0.5)
        - _pct_rank_cs("accruals").fillna(0.5)
    )
    d["value_quality"] = d["quality"]
    return d

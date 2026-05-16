from __future__ import annotations

import warnings

import pandas as pd


def validate_membership_panel(
    membership: pd.DataFrame,
    *,
    rebalance_dates: pd.DatetimeIndex | None = None,
) -> list[str]:
    """Return a list of validation warnings (empty if OK)."""
    msgs: list[str] = []
    if membership.empty:
        msgs.append("membership panel is empty")
        return msgs
    need = {"date", "ticker", "in_universe"}
    missing = need - set(membership.columns)
    if missing:
        msgs.append(f"membership missing columns: {sorted(missing)}")
    if rebalance_dates is not None and not membership.empty:
        rb = pd.DatetimeIndex(sorted(pd.DatetimeIndex(rebalance_dates).normalize()))
        m_dates = set(pd.to_datetime(membership["date"]).dt.normalize())
        hits = sum(1 for d in rb if d in m_dates)
        if hits < max(1, int(0.2 * len(rb))):
            msgs.append(
                "few membership rows match rebalance calendar dates; "
                "rows are forward-filled per ticker to each rebalance (see expand_membership_to_rebalances)."
            )
    return msgs


def expand_membership_to_rebalances(
    membership: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    tickers: list[str],
    *,
    absent_ticker_default_in: bool = True,
) -> pd.DataFrame:
    """Point-in-time style panel: for each rebalance date and ticker, infer `in_universe`.

    Sparse `membership` rows are propagated with `merge_asof(..., direction='backward')` so each
    ticker carries forward its last known index status as of that rebalance.

    Tickers present in `tickers` but never appearing in `membership` default to
    `absent_ticker_default_in` (True = do not drop for lack of rows).
    """
    rb = pd.DatetimeIndex(sorted(pd.DatetimeIndex(rebalance_dates).normalize()))
    known = set(membership["ticker"].astype(str).str.upper())
    parts: list[pd.DataFrame] = []
    m = membership.sort_values(["ticker", "date"]).copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m["ticker"] = m["ticker"].astype(str).str.upper()
    for sym in sorted({str(s).upper() for s in tickers}):
        base = pd.DataFrame({"date": rb, "ticker": sym})
        if sym not in known:
            base["in_universe"] = bool(absent_ticker_default_in)
            parts.append(base)
            continue
        g = m[m["ticker"] == sym][["date", "in_universe"]].drop_duplicates("date", keep="last")
        b = pd.merge_asof(base.sort_values("date"), g, on="date", direction="backward")
        b["ticker"] = sym
        b["in_universe"] = b["in_universe"].fillna(False).astype(bool)
        parts.append(b)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "ticker"])

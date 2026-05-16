from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from pandas.api.types import is_datetime64tz_dtype

from factor_lab.data.cache import cache_key, cache_path
from factor_lab.settings import AppConfig, ensure_dir


def _naive_normalized_dates(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series)
    if is_datetime64tz_dtype(dt):
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    return dt.dt.normalize()


def _download_prices(symbol: str, start: str, end: str | None, cache_dir: Path) -> pd.DataFrame:
    end_excl = None
    if end:
        end_dt = pd.Timestamp(end) + pd.Timedelta(days=1)
        end_excl = end_dt.strftime("%Y-%m-%d")
    key = cache_key(["yfinance", "prices", symbol, start, end_excl or "open"])
    path = cache_path(cache_dir, "prices", key)
    if path.exists():
        df = pd.read_parquet(path)
        df["date"] = _naive_normalized_dates(df["date"])
        return df
    t = yf.Ticker(symbol)
    df = t.history(start=start, end=end_excl, auto_adjust=True, actions=False)
    if df.empty:
        out = pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
        out.to_parquet(path, index=False)
        return out
    df = df.rename_axis("date").reset_index()
    df["date"] = _naive_normalized_dates(df["date"])
    df["ticker"] = symbol
    cols = ["date", "ticker", "Open", "High", "Low", "Close", "Volume"]
    df = df[cols].rename(
        columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    time.sleep(0.05)
    return df


def download_price_panel(
    tickers: list[str],
    cfg: AppConfig,
    *,
    start: str,
    end: str | None,
) -> pd.DataFrame:
    cache_root = ensure_dir(cfg.cache_dir)
    frames: list[pd.DataFrame] = []
    batch = max(1, cfg.data.price_batch_size)
    for i, sym in enumerate(tickers):
        if i and i % batch == 0:
            time.sleep(1.0)
        frames.append(_download_prices(sym, start, end, cache_root))
    out = pd.concat(frames, ignore_index=True)
    if out.empty:
        return out
    out = out.sort_values(["ticker", "date"])
    out["ret_1d"] = out.groupby("ticker")["close"].pct_change()
    return out


def _earnings_dates_for_ticker(sym: str, cache_root: Path, start: str, end: str | None) -> pd.DataFrame:
    key = cache_key(["yfinance", "earnings", sym, start, end or "open"])
    path = cache_path(cache_root, "earnings", key)
    if path.exists():
        return pd.read_parquet(path)
    rows: list[pd.Timestamp] = []
    try:
        t = yf.Ticker(sym)
        ed = t.get_earnings_dates(limit=40) if hasattr(t, "get_earnings_dates") else None
        if ed is None:
            ed = getattr(t, "earnings_dates", None)
        if ed is None or (hasattr(ed, "empty") and ed.empty):
            pass
        else:
            if isinstance(ed, pd.DataFrame):
                idx = ed.index
                if isinstance(idx, pd.DatetimeIndex):
                    rows = list(idx.normalize())
                else:
                    cand = [c for c in ed.columns if "date" in str(c).lower()]
                    col = cand[0] if cand else ed.columns[0]
                    rows = list(pd.to_datetime(ed[col], errors="coerce").dropna().dt.normalize())
    except Exception:
        rows = []
    out = pd.DataFrame({"date": pd.to_datetime(rows).normalize(), "ticker": sym})
    if end:
        out = out[out["date"] <= pd.Timestamp(end).normalize()]
    out = out[out["date"] >= pd.Timestamp(start).normalize()]
    out = out.drop_duplicates(["date", "ticker"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    time.sleep(0.06)
    return out


def download_earnings_dates(
    tickers: list[str],
    cfg: AppConfig,
    *,
    start: str,
    end: str | None,
) -> pd.DataFrame:
    if cfg.data.skip_earnings_car:
        return pd.DataFrame(columns=["date", "ticker"])
    cache_root = ensure_dir(cfg.cache_dir)
    frames = [_earnings_dates_for_ticker(sym, cache_root, start, end) for sym in tickers]
    if not frames:
        return pd.DataFrame(columns=["date", "ticker"])
    return pd.concat(frames, ignore_index=True)


def _statement_to_long(df: pd.DataFrame | pd.Series | None, ticker: str, name: str) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["period_end", "ticker", "field", "value", "statement"])
    if df is None:
        return empty
    if not isinstance(df, pd.DataFrame):
        return empty
    dft = df.copy()
    if dft.empty or dft.shape[1] == 0:
        return empty
    dft.columns = pd.to_datetime(dft.columns, errors="coerce")
    dft = dft.loc[:, dft.columns.notna()]
    if dft.shape[1] == 0:
        return empty
    dft = dft.rename_axis("field").reset_index()
    try:
        long = dft.melt(id_vars=["field"], var_name="period_end", value_name="value")
    except Exception:
        return empty
    long["ticker"] = ticker
    long["statement"] = name
    long["period_end"] = pd.to_datetime(long["period_end"]).dt.normalize()
    return long[["period_end", "ticker", "field", "value", "statement"]]


def download_fundamentals_long(
    tickers: list[str],
    cfg: AppConfig,
) -> pd.DataFrame:
    cache_root = ensure_dir(cfg.cache_dir)
    frames: list[pd.DataFrame] = []
    for i, sym in enumerate(tickers):
        if i and i % 15 == 0:
            time.sleep(0.5)
        key = cache_key(["yfinance", "fundamentals", sym])
        path = cache_path(cache_root, "fundamentals", key)
        if path.exists():
            frames.append(pd.read_parquet(path))
            continue
        t = yf.Ticker(sym)
        parts = [
            _statement_to_long(t.financials, sym, "financials"),
            _statement_to_long(t.balance_sheet, sym, "balance_sheet"),
            _statement_to_long(t.cashflow, sym, "cashflow"),
        ]
        long = pd.concat(parts, ignore_index=True)
        long = long.dropna(subset=["value"], how="all")
        path.parent.mkdir(parents=True, exist_ok=True)
        long.to_parquet(path, index=False)
        frames.append(long)
        time.sleep(0.08)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

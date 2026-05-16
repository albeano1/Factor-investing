from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from factor_lab.settings import AppConfig


def fetch_sp500_tickers_wikipedia() -> list[str]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "factor-lab/0.1 (research)"}
    resp = requests.get(url, timeout=60, headers=headers)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = tables[0]
    sym = df["Symbol"].astype(str).str.replace(".", "-", regex=False)
    return sorted(sym.unique().tolist())


def load_tickers_from_file(path: str | Path) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return sorted({ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")})


def load_universe_tickers(cfg: AppConfig) -> list[str]:
    if cfg.universe.source == "tickers_file":
        if not cfg.universe.tickers_file:
            raise ValueError("universe.tickers_file required when source=tickers_file")
        return load_tickers_from_file(cfg.universe.tickers_file)
    return fetch_sp500_tickers_wikipedia()


def load_membership_panel(path: str | Path) -> pd.DataFrame:
    """Columns: date, ticker, in_universe (bool or 0/1)."""
    df = pd.read_csv(path, parse_dates=["date"])
    if "in_universe" not in df.columns:
        raise ValueError("membership_csv must include in_universe column")
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["in_universe"] = df["in_universe"].astype(str).str.lower().isin(["1", "true", "yes", "t"])
    return df[["date", "ticker", "in_universe"]].sort_values(["date", "ticker"])

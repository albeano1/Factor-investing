from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_alt_data_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_csv(p, parse_dates=["date"])
    if "ticker" not in df.columns:
        raise ValueError("alt_data_csv must include date and ticker columns")
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    feature_cols = [c for c in df.columns if c not in {"date", "ticker"}]
    if not feature_cols:
        raise ValueError("alt_data_csv must include at least one feature column")
    return df[["date", "ticker", *feature_cols]]


def merge_alt_features(
    base: pd.DataFrame,
    alt: pd.DataFrame,
    *,
    prefix: str = "alt_",
) -> pd.DataFrame:
    feat_cols = [c for c in alt.columns if c not in {"date", "ticker"}]
    a = alt.copy()
    rename = {c: f"{prefix}{c}" for c in feat_cols}
    a = a.rename(columns=rename)
    return base.merge(a, on=["date", "ticker"], how="left")

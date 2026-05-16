from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize(series: pd.Series, n_std: float) -> pd.Series:
    s = series.astype(float)
    if s.notna().sum() < 2:
        return s
    mu = s.mean()
    sig = s.std(ddof=0)
    if not np.isfinite(sig) or sig == 0:
        return s
    lo, hi = mu - n_std * sig, mu + n_std * sig
    return s.clip(lo, hi)


def winsorize_cs(df: pd.DataFrame, col: str, n_std: float, *, date_col: str = "date") -> pd.Series:
    return df.groupby(date_col, group_keys=False)[col].transform(lambda s: winsorize(s, n_std))


def cross_section_zscore(df: pd.DataFrame, col: str, *, date_col: str = "date") -> pd.Series:
    def _z(s: pd.Series) -> pd.Series:
        x = s.astype(float)
        mu = x.mean()
        sig = x.std(ddof=0)
        if not np.isfinite(sig) or sig == 0:
            return pd.Series(np.nan, index=x.index)
        return (x - mu) / sig

    return df.groupby(date_col, group_keys=False)[col].transform(_z)

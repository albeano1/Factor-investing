from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from factor_lab.settings import AppConfig


def cross_sectional_ic_merged(
    merged: pd.DataFrame,
    *,
    factor_col: str,
    ret_col: str,
    cfg: AppConfig,
) -> pd.DataFrame:
    m = cfg.research.ic_method
    rows: list[dict] = []
    for dt, g in merged.groupby("date"):
        x = g[factor_col].astype(float)
        y = g[ret_col].astype(float)
        mask = x.notna() & y.notna()
        if mask.sum() < 5:
            continue
        if m == "spearman":
            ic, _ = stats.spearmanr(x[mask], y[mask])
        else:
            ic, _ = stats.pearsonr(x[mask], y[mask])
        rows.append({"date": dt, "ic": float(ic)})
    return pd.DataFrame(rows).sort_values("date")


def summarize_ic(ic_ts: pd.DataFrame) -> dict:
    if ic_ts is None or ic_ts.empty:
        return {"mean_ic": np.nan, "std_ic": np.nan, "ic_ir": np.nan, "hit_rate": np.nan, "n": 0}
    x = ic_ts["ic"].astype(float)
    mu = float(x.mean())
    sig = float(x.std(ddof=0))
    ir = mu / sig if sig and np.isfinite(sig) else np.nan
    hit = float((x > 0).mean())
    return {"mean_ic": mu, "std_ic": sig, "ic_ir": ir, "hit_rate": hit, "n": int(len(x))}


def ic_decay_table(
    snap: pd.DataFrame,
    prices_with_fwds: pd.DataFrame,
    *,
    factor_col: str,
    horizons: list[int],
    cfg: AppConfig,
) -> pd.DataFrame:
    rows: list[dict] = []
    for h in horizons:
        col = f"fwd_ret_{h}"
        if col not in prices_with_fwds.columns:
            continue
        m = snap.merge(
            prices_with_fwds[["date", "ticker", col]],
            on=["date", "ticker"],
            how="inner",
        )
        ic_ts = cross_sectional_ic_merged(m, factor_col=factor_col, ret_col=col, cfg=cfg)
        summ = summarize_ic(ic_ts)
        rows.append({"horizon_days": h, **summ})
    return pd.DataFrame(rows)


def write_ic_artifacts(
    out_dir: Path,
    factor_name: str,
    ic_ts: pd.DataFrame,
    decay: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ic_ts.empty:
        ic_ts.to_csv(out_dir / f"ic_ts_{factor_name}.csv", index=False)
    if not decay.empty:
        decay.to_csv(out_dir / f"ic_decay_{factor_name}.csv", index=False)


def write_metrics_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))

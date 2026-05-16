from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.settings import AppConfig


def assign_quantiles(
    snap: pd.DataFrame,
    *,
    factor_col: str,
    n_q: int,
) -> pd.DataFrame:
    g = snap.copy()

    def bucket(s: pd.Series) -> pd.Series:
        x = s.astype(float)
        if x.notna().sum() < max(n_q * 3, 10):
            return pd.Series(np.nan, index=x.index)
        r = x.rank(method="first")
        n = int(x.notna().sum())
        q = np.ceil(r / max(n, 1) * n_q).clip(1, n_q)
        return q.astype(int)

    g["q"] = g.groupby("date", group_keys=False)[factor_col].transform(bucket)
    return g


def quintile_long_short_returns(
    snap_with_fwd: pd.DataFrame,
    *,
    factor_col: str,
    ret_col: str,
    cfg: AppConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bc = cfg.backtest
    g = assign_quantiles(snap_with_fwd, factor_col=factor_col, n_q=bc.n_quantiles)
    rows: list[dict] = []
    pos_rows: list[dict] = []
    for dt, gg in g.groupby("date"):
        long_t = set(gg.loc[gg["q"] == bc.long_quantile, "ticker"])
        short_t = set(gg.loc[gg["q"] == bc.short_quantile, "ticker"])
        if not long_t or not short_t:
            continue
        r_long = gg[gg["ticker"].isin(long_t)][ret_col].astype(float).mean()
        r_short = gg[gg["ticker"].isin(short_t)][ret_col].astype(float).mean()
        gross = float(r_long - r_short)
        rows.append({"date": dt, "gross_ls": gross, "n_long": len(long_t), "n_short": len(short_t)})
        for t in long_t:
            pos_rows.append({"date": dt, "ticker": t, "weight": 1.0 / len(long_t)})
        for t in short_t:
            pos_rows.append({"date": dt, "ticker": t, "weight": -1.0 / len(short_t)})
    rets = pd.DataFrame(rows).sort_values("date")
    pos = pd.DataFrame(pos_rows)
    return rets, pos


def turnover_from_positions(pos: pd.DataFrame) -> pd.Series:
    if pos.empty:
        return pd.Series(dtype=float)
    wide = pos.pivot_table(index="date", columns="ticker", values="weight", aggfunc="sum").fillna(0.0)
    chg = wide.diff().abs().sum(axis=1)
    chg.iloc[0] = wide.iloc[0].abs().sum()
    return chg.rename("turnover")


def apply_costs(
    rets: pd.DataFrame,
    turnover: pd.Series,
    cost_bps_per_unit_turnover: float,
) -> pd.DataFrame:
    out = rets.copy().set_index("date")
    out["turnover"] = turnover.reindex(out.index).fillna(0.0)
    cost_rate = float(cost_bps_per_unit_turnover) / 10000.0
    out["costs"] = out["turnover"] * cost_rate
    out["net_ls"] = out["gross_ls"] - out["costs"]
    return out.reset_index()


def equity_curve(period_rets: pd.DataFrame, *, ret_col: str = "net_ls") -> pd.DataFrame:
    x = period_rets.sort_values("date").copy()
    x["equity"] = (1.0 + x[ret_col].astype(float)).cumprod()
    return x


def max_drawdown(eq: pd.Series) -> float:
    if eq.empty:
        return float(np.nan)
    peak = eq.cummax()
    dd = eq / peak - 1.0
    return float(dd.min())


def annualized_sharpe(daily_or_period_rets: pd.Series, *, periods_per_year: float) -> float:
    r = daily_or_period_rets.dropna().astype(float)
    if len(r) < 2:
        return float(np.nan)
    mu = float(r.mean())
    sig = float(r.std(ddof=0))
    if not np.isfinite(sig) or sig == 0:
        return float(np.nan)
    return float(np.sqrt(periods_per_year) * mu / sig)


def calmar_ratio(total_return: float, max_dd: float, years: float) -> float:
    if not years or years <= 0 or not np.isfinite(max_dd) or max_dd >= 0:
        return float(np.nan)
    ann = (1.0 + total_return) ** (1.0 / years) - 1.0
    return float(ann / abs(max_dd))


def backtest_summary(
    period_rets: pd.DataFrame,
    *,
    periods_per_year: float,
    cost_sweep_bps: list[float] | None = None,
) -> dict:
    cost_sweep_bps = cost_sweep_bps or [0.0, 5.0, 10.0, 20.0]
    x0 = period_rets.sort_values("date")
    eq = equity_curve(x0, ret_col="net_ls")
    dd = max_drawdown(eq["equity"])
    years = (eq["date"].iloc[-1] - eq["date"].iloc[0]).days / 365.25 if len(eq) > 1 else float(np.nan)
    tot = float(eq["equity"].iloc[-1] - 1.0) if len(eq) else float(np.nan)
    sharp = annualized_sharpe(x0["net_ls"], periods_per_year=periods_per_year)
    sens: dict[str, float] = {}
    if "turnover" in x0.columns:
        mean_turn = x0["turnover"].astype(float)
        base_gross = x0["gross_ls"].astype(float)
        for bps in cost_sweep_bps:
            net_series = 1.0 + base_gross - mean_turn * (bps / 10000.0)
            sens[str(int(bps))] = float(net_series.prod() - 1.0)
    out = {
        "n_periods": int(len(x0)),
        "total_return_net": tot,
        "max_drawdown": dd,
        "sharpe_net": sharp,
        "calmar_net": calmar_ratio(tot, dd, float(years)) if np.isfinite(years) else float(np.nan),
        "mean_turnover": float(x0["turnover"].mean()) if "turnover" in x0.columns else float(np.nan),
        "mean_gross_ls": float(x0["gross_ls"].mean()),
        "mean_net_ls": float(x0["net_ls"].mean()),
        "approx_cumulative_return_cost_sweep": sens,
    }
    return out

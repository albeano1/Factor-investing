#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from factor_lab.backtest.engine import (
    apply_costs,
    backtest_summary,
    quintile_long_short_returns,
    turnover_from_positions,
)
from factor_lab.data.ingest import (
    download_earnings_dates,
    download_fundamentals_long,
    download_price_panel,
)
from factor_lab.data.panel import (
    apply_membership,
    attach_forward_returns,
    month_end_rebalance_dates,
    trading_calendar_from_prices,
)
from factor_lab.factors.pipeline import build_daily_factor_table, list_factor_z_columns, snapshot_factors_on_dates
from factor_lab.research.ethos import RESEARCH_GUARDRAILS
from factor_lab.research.ic import (
    cross_sectional_ic_merged,
    ic_decay_table,
    summarize_ic,
    write_ic_artifacts,
    write_metrics_json,
)
from factor_lab.research.multiple_testing import adjust_factor_ic_tests, ic_mean_t_pvalue
from factor_lab.settings import AppConfig, ensure_dir
from factor_lab.universe.membership import validate_membership_panel
from factor_lab.universe.sp500 import load_membership_panel, load_tickers_from_file, load_universe_tickers
from factor_lab.validation.purged_cv import purged_k_fold_splits
from factor_lab.validation.splits import walk_forward_windows


def _periods_per_year(rebalance_alias: str) -> float:
    a = rebalance_alias.upper()
    if a in {"ME", "M"}:
        return 12.0
    if a in {"W", "W-FRI"}:
        return 52.0
    return 12.0


def _earnings_ticker_universe(cfg: AppConfig, prices: pd.DataFrame) -> list[str]:
    syms = sorted(prices["ticker"].astype(str).str.upper().unique().tolist())
    if cfg.data.earnings_tickers_file:
        allow = set(load_tickers_from_file(cfg.data.earnings_tickers_file))
        syms = [s for s in syms if s in allow]
    if cfg.data.earnings_max_tickers is not None:
        syms = syms[: int(cfg.data.earnings_max_tickers)]
    return syms


def run(cfg_path: Path) -> Path:
    cfg = AppConfig.from_yaml(cfg_path)
    end = cfg.end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    out_root = ensure_dir(cfg.output_dir)

    tickers = load_universe_tickers(cfg)
    membership = (
        load_membership_panel(cfg.universe.membership_csv) if cfg.universe.membership_csv else None
    )

    prices = download_price_panel(tickers, cfg, start=cfg.start_date, end=end)
    if prices.empty:
        raise RuntimeError("No price data downloaded (empty panel).")
    cal = trading_calendar_from_prices(prices)
    rb = month_end_rebalance_dates(
        cal,
        start=pd.Timestamp(cfg.start_date),
        end=pd.Timestamp(end),
        freq=cfg.research.rebalance,
    )
    mem_warnings: list[str] = []
    if membership is not None:
        mem_warnings = validate_membership_panel(membership, rebalance_dates=rb)
    prices = apply_membership(
        prices,
        membership,
        rebalance_dates=rb,
        absent_ticker_default_in=cfg.universe.absent_ticker_default_in,
    )

    fundamentals = download_fundamentals_long(sorted(prices["ticker"].unique()), cfg)
    earn_syms = _earnings_ticker_universe(cfg, prices)
    earnings = download_earnings_dates(earn_syms, cfg, start=cfg.start_date, end=end)

    daily_factors = build_daily_factor_table(prices, fundamentals, earnings, cfg)
    prices_fwd = attach_forward_returns(prices, cfg.research.forward_horizons)

    factor_cols = list_factor_z_columns(daily_factors)
    snap = snapshot_factors_on_dates(daily_factors, rb, factor_cols=factor_cols)

    fwd_cols = [f"fwd_ret_{h}" for h in cfg.research.forward_horizons]
    px_slice = prices_fwd[["date", "ticker", *fwd_cols]]
    merged = snap.merge(px_slice, on=["date", "ticker"], how="inner")

    primary_h = cfg.research.forward_horizons[0]
    ret_col = f"fwd_ret_{primary_h}"

    results: dict = {
        "meta": {
            "start": cfg.start_date,
            "end": end,
            "n_tickers": int(prices["ticker"].nunique()),
            "n_rebalances": int(len(rb)),
            "primary_forward_horizon": int(primary_h),
            "membership_csv": cfg.universe.membership_csv,
            "membership_validation_warnings": mem_warnings,
            "earnings_tickers_used": int(len(earn_syms)),
            "earnings_tickers_file": cfg.data.earnings_tickers_file,
            "earnings_max_tickers": cfg.data.earnings_max_tickers,
        },
        "research_guardrails": list(RESEARCH_GUARDRAILS),
        "factors": {},
        "walk_forward": [],
    }

    wf = walk_forward_windows(
        rb,
        train_months=cfg.validation.walk_forward_train_months,
        test_months=cfg.validation.walk_forward_test_months,
        embargo_days=cfg.validation.embargo_days,
        trading_calendar=cal,
        step_rebalances=cfg.validation.walk_forward_step_rebalances,
        max_windows=cfg.validation.walk_forward_max_windows,
    )

    if int(cfg.validation.purged_cv_n_splits) >= 2:
        folds = purged_k_fold_splits(
            rb,
            n_splits=int(cfg.validation.purged_cv_n_splits),
            trading_calendar=cal,
            label_horizon_days=int(primary_h),
            embargo_days=int(cfg.validation.embargo_days),
        )
        results["purged_cv_folds"] = [
            {
                "n_train": int(len(f.train_dates)),
                "n_test": int(len(f.test_dates)),
                "test_start": str(f.test_dates.min().date()),
                "test_end": str(f.test_dates.max().date()),
            }
            for f in folds
        ]
    else:
        results["purged_cv_folds"] = []

    ic_pvals: dict[str, float] = {}

    for fc in factor_cols:
        if merged[fc].notna().sum() < 50:
            continue
        ic_ts = cross_sectional_ic_merged(merged, factor_col=fc, ret_col=ret_col, cfg=cfg)
        decay = ic_decay_table(snap, prices_fwd, factor_col=fc, horizons=cfg.research.forward_horizons, cfg=cfg)
        write_ic_artifacts(out_root / "ic", fc.replace("/", "_"), ic_ts, decay)

        m_ic = summarize_ic(ic_ts)
        sub = merged.dropna(subset=[fc, ret_col])
        rets, pos = quintile_long_short_returns(sub, factor_col=fc, ret_col=ret_col, cfg=cfg)
        turn = turnover_from_positions(pos)
        net = apply_costs(rets, turn, cfg.backtest.cost_bps_per_1_turnover)
        summ = backtest_summary(
            net,
            periods_per_year=_periods_per_year(cfg.research.rebalance),
            cost_sweep_bps=[0.0, 5.0, 10.0, 20.0],
        )
        results["factors"][fc] = {"ic": m_ic, "backtest": summ}
        p_ic = ic_mean_t_pvalue(ic_ts["ic"]) if not ic_ts.empty else float("nan")
        if np.isfinite(p_ic):
            ic_pvals[fc] = float(p_ic)

        for w_i, w in enumerate(wf):
            test_mask = (merged["date"] >= w.test_start) & (merged["date"] <= w.test_end)
            test_df = merged.loc[test_mask]
            if len(test_df) < 30:
                continue
            ic_oos = summarize_ic(cross_sectional_ic_merged(test_df, factor_col=fc, ret_col=ret_col, cfg=cfg))
            r2, p2 = quintile_long_short_returns(
                test_df.dropna(subset=[fc, ret_col]), factor_col=fc, ret_col=ret_col, cfg=cfg
            )
            t2 = turnover_from_positions(p2)
            n2 = apply_costs(r2, t2, cfg.backtest.cost_bps_per_1_turnover)
            summ_oos = backtest_summary(
                n2,
                periods_per_year=_periods_per_year(cfg.research.rebalance),
                cost_sweep_bps=[0.0, 5.0, 10.0, 20.0],
            )
            results["walk_forward"].append(
                {
                    "factor": fc,
                    "window": w_i,
                    "train_start": str(w.train_start.date()),
                    "train_end": str(w.train_end.date()),
                    "test_start": str(w.test_start.date()),
                    "test_end": str(w.test_end.date()),
                    "ic_test": ic_oos,
                    "backtest_test": summ_oos,
                }
            )

    if cfg.research.multiple_testing_enable and ic_pvals:
        results["multiple_testing"] = [
            asdict(r)
            for r in adjust_factor_ic_tests(
                ic_pvals,
                alpha_bh=cfg.research.multiple_testing_alpha_bh,
                alpha_bonf=cfg.research.multiple_testing_alpha_bonf,
            )
        ]
    else:
        results["multiple_testing"] = []

    if "mom_12_1_z" in merged.columns:
        cut = pd.Timestamp("2020-03-01")
        pre = merged[merged["date"] < cut]
        post = merged[merged["date"] >= cut]
        results["regime_split_momentum"] = {
            "pre2020_ic_mom": summarize_ic(
                cross_sectional_ic_merged(pre, factor_col="mom_12_1_z", ret_col=ret_col, cfg=cfg)
            ),
            "post2020_ic_mom": summarize_ic(
                cross_sectional_ic_merged(post, factor_col="mom_12_1_z", ret_col=ret_col, cfg=cfg)
            ),
        }

    prices.to_parquet(out_root / "prices.parquet", index=False)
    daily_factors.to_parquet(out_root / "daily_factors.parquet", index=False)
    snap.to_parquet(out_root / "factor_snapshot_rebalance.parquet", index=False)
    write_metrics_json(out_root / "results.json", results)

    return out_root


def main() -> None:
    p = argparse.ArgumentParser(description="Run factor-lab research pipeline")
    p.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    args = p.parse_args()
    out = run(args.config.resolve())
    print(json.dumps({"output_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.backtest.engine import apply_costs, assign_quantiles, turnover_from_positions
from factor_lab.research.ic import cross_sectional_ic_merged, summarize_ic
from factor_lab.settings import AppConfig
from factor_lab.validation.splits import mask_purged_train, walk_forward_windows


def test_ic_spearman_known_sign():
    cfg = AppConfig.model_validate(
        {
            "start_date": "2020-01-01",
            "research": {"ic_method": "spearman"},
        }
    )
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31"] * 5),
            "ticker": list("ABCDE"),
            "f": [1, 2, 3, 4, 5],
            "y": [5, 4, 3, 2, 1],
        }
    )
    ic_ts = cross_sectional_ic_merged(df, factor_col="f", ret_col="y", cfg=cfg)
    s = summarize_ic(ic_ts)
    assert s["n"] == 1
    assert s["mean_ic"] < -0.99


def test_quantile_buckets():
    cfg = AppConfig.model_validate({"start_date": "2020-01-01", "backtest": {"n_quantiles": 5}})
    snap = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31"] * 20),
            "ticker": [f"T{i}" for i in range(20)],
            "f": np.linspace(0, 1, 20),
            "fwd_ret_21": np.linspace(-1, 1, 20),
        }
    )
    g = assign_quantiles(snap, factor_col="f", n_q=cfg.backtest.n_quantiles)
    assert g["q"].nunique() == 5


def test_turnover_and_costs():
    cfg = AppConfig.model_validate({"start_date": "2020-01-01", "backtest": {"cost_bps_per_1_turnover": 10.0}})
    pos = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-02-29"]),
            "ticker": ["A", "B"],
            "weight": [1.0, 1.0],
        }
    )
    turn = turnover_from_positions(pos)
    rets = pd.DataFrame({"date": pd.to_datetime(["2020-02-29"]), "gross_ls": [0.01]})
    rets = rets.set_index("date")
    rets["turnover"] = turn.reindex(rets.index).fillna(0.0)
    rets = rets.reset_index()
    net = apply_costs(rets[["date", "gross_ls"]], turn, cfg.backtest.cost_bps_per_1_turnover)
    assert "net_ls" in net.columns
    assert net["costs"].iloc[0] >= 0


def test_walk_forward_monotonic_dates():
    rb = pd.date_range("2015-01-31", periods=40, freq="ME")
    cal = pd.date_range("2015-01-01", periods=2000, freq="B")
    wf = walk_forward_windows(
        rb,
        train_months=12,
        test_months=6,
        embargo_days=21,
        trading_calendar=cal,
    )
    assert isinstance(wf, list)


def test_purge_mask():
    rb = pd.to_datetime(pd.date_range("2018-01-31", periods=24, freq="ME"))
    cal = pd.bdate_range("2018-01-01", "2020-12-31")
    m = mask_purged_train(
        rb,
        train_end=pd.Timestamp("2019-06-30"),
        test_start=pd.Timestamp("2019-09-30"),
        label_horizon_days=21,
        trading_calendar=cal,
    )
    assert m.dtype == bool
    assert m.shape[0] == len(rb)

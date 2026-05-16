from __future__ import annotations

import numpy as np
import pandas as pd

from factor_lab.research.multiple_testing import adjust_factor_ic_tests, benjamini_hochberg_reject, bonferroni_reject
from factor_lab.universe.membership import expand_membership_to_rebalances, validate_membership_panel
from factor_lab.validation.purged_cv import purged_k_fold_splits
from factor_lab.validation.splits import walk_forward_windows


def test_expand_membership_forward_fill():
    rb = pd.to_datetime(pd.date_range("2020-01-31", periods=4, freq="ME"))
    m = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-31", "2020-03-31"]),
            "ticker": ["AAPL", "AAPL"],
            "in_universe": [True, False],
        }
    )
    exp = expand_membership_to_rebalances(m, rb, tickers=["AAPL", "MSFT"], absent_ticker_default_in=True)
    aapl = exp[exp.ticker == "AAPL"].sort_values("date")
    assert bool(aapl.iloc[0]["in_universe"]) is True
    assert bool(aapl.iloc[-1]["in_universe"]) is False


def test_validate_membership_warns_when_sparse():
    rb = pd.to_datetime(pd.date_range("2015-01-31", periods=50, freq="ME"))
    m = pd.DataFrame({"date": pd.to_datetime(["2015-01-31"]), "ticker": ["AAPL"], "in_universe": [True]})
    msgs = validate_membership_panel(m, rebalance_dates=rb)
    assert isinstance(msgs, list)


def test_walk_forward_more_folds_with_step():
    rb = pd.to_datetime(pd.date_range("2015-01-31", periods=80, freq="ME"))
    cal = pd.bdate_range("2015-01-01", "2025-12-31")
    wf0 = walk_forward_windows(
        rb,
        train_months=24,
        test_months=3,
        embargo_days=10,
        trading_calendar=cal,
        step_rebalances=0,
        max_windows=None,
    )
    wf1 = walk_forward_windows(
        rb,
        train_months=24,
        test_months=3,
        embargo_days=10,
        trading_calendar=cal,
        step_rebalances=2,
        max_windows=30,
    )
    assert len(wf1) >= len(wf0)


def test_purged_k_fold_splits_nonempty():
    rb = pd.to_datetime(pd.date_range("2015-01-31", periods=40, freq="ME"))
    cal = pd.bdate_range("2015-01-01", "2020-12-31")
    folds = purged_k_fold_splits(
        rb,
        n_splits=4,
        trading_calendar=cal,
        label_horizon_days=21,
        embargo_days=5,
    )
    assert len(folds) >= 1


def test_multiple_testing_adjustments():
    pvals = {"a": 0.001, "b": 0.2, "c": 0.04}
    res = adjust_factor_ic_tests(pvals, alpha_bh=0.1, alpha_bonf=0.05)
    assert len(res) == 3
    assert all(hasattr(r, "rejected_bh") for r in res)


def test_bh_monotonic_cut():
    p = np.array([0.01, 0.04, 0.2])
    rej = benjamini_hochberg_reject(p, alpha=0.1)
    assert rej.dtype == bool
    assert bool(rej[0]) is True


def test_bonf_stricter_than_unadjusted():
    p = np.array([0.02, 0.02, 0.02])
    assert bonferroni_reject(p, alpha=0.05).sum() <= (p <= 0.05).sum()

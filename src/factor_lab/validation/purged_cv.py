from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedFold:
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def purged_k_fold_splits(
    rebalance_dates: pd.DatetimeIndex,
    *,
    n_splits: int,
    trading_calendar: pd.DatetimeIndex,
    label_horizon_days: int,
    embargo_days: int,
) -> list[PurgedFold]:
    """Purged K-fold style splits on rebalance dates (for ML / nested research).

    For each test fold (contiguous block of rebalance dates), **purge** training rebalance dates
    whose forward label window (approximated by ``label_horizon_days`` on the trading calendar)
    could overlap the test interval or the post-test embargo gap.

    This is a simplified cousin of Lopez de Prado's purged CV: it operates on **rebalance dates**
    rather than every sample row, and uses a single horizon scalar as a conservative overlap proxy.
    """
    rb = pd.DatetimeIndex(sorted(pd.DatetimeIndex(rebalance_dates).normalize()))
    cal = pd.DatetimeIndex(sorted(trading_calendar.normalize()))
    n = len(rb)
    if n_splits < 2 or n < n_splits + 3:
        return []
    fold_sizes = [n // n_splits + (1 if i < n % n_splits else 0) for i in range(n_splits)]
    folds: list[PurgedFold] = []
    start = 0
    for fs in fold_sizes:
        if fs <= 0:
            continue
        test_idx = np.arange(start, start + fs)
        start += fs
        test_dates = rb[test_idx]
        t0, t1 = test_dates.min(), test_dates.max()
        # Map test calendar span to trading indices for purge padding
        i0 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(t0).normalize())))
        i1 = int(np.searchsorted(cal.values, np.datetime64(pd.Timestamp(t1).normalize())))
        pad_pre = max(0, i0 - int(label_horizon_days))
        pad_post = min(len(cal) - 1, i1 + int(label_horizon_days) + int(embargo_days))
        purge_lo = cal[pad_pre]
        purge_hi = cal[pad_post]
        train_dates = rb[(rb < purge_lo) | (rb > purge_hi)]
        if len(train_dates) < 6 or len(test_dates) < 2:
            continue
        folds.append(PurgedFold(train_dates=train_dates, test_dates=test_dates))
    return folds

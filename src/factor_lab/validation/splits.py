from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WalkForwardWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_windows(
    rebalance_dates: pd.DatetimeIndex,
    *,
    train_months: int,
    test_months: int,
    embargo_days: int,
    trading_calendar: pd.DatetimeIndex,
    step_rebalances: int = 0,
    max_windows: int | None = None,
) -> list[WalkForwardWindow]:
    """Rolling / expanding walk-forward windows on sorted rebalance dates.

    - If ``step_rebalances == 0`` (default): advance the anchor to the first rebalance **strictly
      after** the prior test window (non-overlapping folds; fewer windows).
    - If ``step_rebalances > 0``: advance the train anchor by that many rebalance bars each fold,
      producing **more overlapping folds** (use with ``max_windows`` to cap runtime).

    After training, the test segment begins after ``embargo_days`` from ``train_end``.
    """
    _ = trading_calendar
    rb = sorted(pd.DatetimeIndex(rebalance_dates).normalize())
    if len(rb) < 8:
        return []
    windows: list[WalkForwardWindow] = []
    start_idx = 0
    while start_idx < len(rb):
        t0 = rb[start_idx]
        t_train_end = t0 + pd.DateOffset(months=train_months)
        train_rb = [d for d in rb if d >= t0 and d <= t_train_end]
        if len(train_rb) < 6:
            break
        last_train = train_rb[-1]
        earliest_test = last_train + pd.Timedelta(days=int(embargo_days))
        test_start = next((d for d in rb if d > earliest_test), None)
        if test_start is None:
            break
        test_end_limit = test_start + pd.DateOffset(months=test_months)
        test_rb = [d for d in rb if d >= test_start and d <= test_end_limit]
        if len(test_rb) < 1:
            break
        windows.append(
            WalkForwardWindow(
                train_start=t0,
                train_end=last_train,
                test_start=test_rb[0],
                test_end=test_rb[-1],
            )
        )
        if max_windows is not None and len(windows) >= int(max_windows):
            break
        if int(step_rebalances) > 0:
            start_idx += int(step_rebalances)
        else:
            try:
                last_test_i = rb.index(test_rb[-1])
            except ValueError:
                last_test_i = int(
                    np.searchsorted(np.array(rb, dtype="datetime64[ns]"), np.datetime64(test_rb[-1]))
                )
            start_idx = last_test_i + 1
    return windows


def mask_purged_train(
    rebalance_dates: pd.DatetimeIndex,
    *,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    label_horizon_days: int,
    trading_calendar: pd.DatetimeIndex,
) -> pd.Series:
    """Train-date mask: drop late training signals whose label window could overlap the test set.

    Uses a conservative calendar bound: require signal date < test_start - horizon trading days
    mapped onto the trading calendar index.
    """
    cal = pd.DatetimeIndex(sorted(trading_calendar.normalize()))
    rb = pd.DatetimeIndex(sorted(rebalance_dates.normalize()))
    test_ts = pd.Timestamp(test_start).normalize()
    pos = int(np.searchsorted(cal.values, np.datetime64(test_ts)))
    purge_cut = max(0, pos - int(label_horizon_days))
    purge_before_date = cal[purge_cut]
    keep = (rb <= pd.Timestamp(train_end).normalize()) & (rb < purge_before_date)
    return pd.Series(keep, index=rb)

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class MultipleTestingResult:
    factor: str
    p_value: float
    rejected_bh: bool
    rejected_bonf: bool


def benjamini_hochberg_reject(p_values: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Benjamini–Hochberg FDR control at level ``alpha`` (two-sided tests)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros_like(p, dtype=bool)
    order = np.argsort(p)
    ps = p[order]
    crit = (np.arange(1, m + 1) / m) * alpha
    passed = ps <= crit
    if not np.any(passed):
        rej_sorted = np.zeros(m, dtype=bool)
    else:
        max_k = int(np.where(passed)[0].max())
        cut = float(ps[max_k])
        rej_sorted = ps <= cut
    out = np.zeros(m, dtype=bool)
    out[order] = rej_sorted
    return out


def bonferroni_reject(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros_like(p, dtype=bool)
    return p <= (alpha / max(m, 1))


def ic_mean_t_pvalue(ic_series: pd.Series) -> float:
    """Two-sided p-value for mean IC == 0 (i.i.d. approximation; IC is not i.i.d.)."""
    x = ic_series.dropna().astype(float).to_numpy()
    if len(x) < 3:
        return float("nan")
    _, p = stats.ttest_1samp(x, popmean=0.0, alternative="two-sided")
    return float(p)


def adjust_factor_ic_tests(
    factor_ic_pvalues: dict[str, float],
    *,
    alpha_bh: float = 0.1,
    alpha_bonf: float = 0.05,
) -> list[MultipleTestingResult]:
    names = sorted(factor_ic_pvalues.keys())
    pvals = np.array([factor_ic_pvalues[k] for k in names], dtype=float)
    bh = benjamini_hochberg_reject(pvals, alpha=alpha_bh)
    bf = bonferroni_reject(pvals, alpha=alpha_bonf)
    return [
        MultipleTestingResult(factor=n, p_value=float(p), rejected_bh=bool(bh[i]), rejected_bonf=bool(bf[i]))
        for i, (n, p) in enumerate(zip(names, pvals, strict=True))
    ]

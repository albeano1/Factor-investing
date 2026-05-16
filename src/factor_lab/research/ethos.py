"""Static research principles embedded in pipeline outputs (not legal/financial advice)."""

RESEARCH_GUARDRAILS: list[str] = [
    "Treat any strong in-sample segment as a hypothesis to break, not a story to sell.",
    "Prefer stability across walk-forward folds and horizons over a single peak statistic.",
    "Transaction costs, borrow, and implementation shortfall can dominate paper Sharpe.",
    "Multiple testing inflates false discoveries; use FDR/Bonferroni when expanding the factor zoo.",
    "Point-in-time index membership reduces survivorship bias; sparse CSVs are forward-filled per ticker.",
    "Earnings CAR here is a free-data proxy, not analyst consensus SUE; vendor data is needed for true surprise.",
    "Purged CV is required when labels overlap in time; rebalance-date purging is a coarse approximation.",
]

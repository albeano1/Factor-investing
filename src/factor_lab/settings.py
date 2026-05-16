from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class UniverseConfig(BaseModel):
    source: Literal["wikipedia", "tickers_file"] = "wikipedia"
    tickers_file: str | None = None
    membership_csv: str | None = None
    # Tickers never listed in membership CSV default to True (kept) vs False (dropped)
    absent_ticker_default_in: bool = True


class DataConfig(BaseModel):
    price_batch_size: int = 50
    fundamentals_lag_days: int = 75
    earnings_window_pre: int = 2
    earnings_window_post: int = 2
    skip_earnings_car: bool = False
    # Limit earnings CAR downloads: optional newline-separated tickers (subset of universe)
    earnings_tickers_file: str | None = None
    # Take first N tickers (sorted) after file filter; null = all
    earnings_max_tickers: int | None = None


class FactorsConfig(BaseModel):
    momentum_lookback_long: int = 252
    momentum_skip_recent: int = 21
    reversal_lookback: int = 21
    vol_lookback: int = 60
    winsor_std: float = 3.0
    alt_data_csv: str | None = None


class ResearchConfig(BaseModel):
    rebalance: str = "ME"
    forward_horizons: list[int] = Field(default_factory=lambda: [21, 42, 63])
    ic_method: Literal["spearman", "pearson"] = "spearman"
    multiple_testing_enable: bool = True
    multiple_testing_alpha_bh: float = 0.1
    multiple_testing_alpha_bonf: float = 0.05


class BacktestConfig(BaseModel):
    n_quantiles: int = 5
    long_quantile: int = 5
    short_quantile: int = 1
    weighting: Literal["equal", "value"] = "equal"
    cost_bps_per_1_turnover: float = 10.0


class ValidationConfig(BaseModel):
    walk_forward_train_months: int = 36
    walk_forward_test_months: int = 6
    embargo_days: int = 21
    # 0 = advance to first rebalance after prior test window (fewer folds).
    # >0 = roll train anchor by this many rebalance bars (more folds; use max_windows).
    walk_forward_step_rebalances: int = 0
    walk_forward_max_windows: int | None = None
    # >=2 enables purged K-fold summary on rebalance dates (for ML workflows)
    purged_cv_n_splits: int = 0


class AppConfig(BaseModel):
    start_date: str
    end_date: str | None = None
    cache_dir: str = "artifacts/cache"
    output_dir: str = "artifacts"
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    factors: FactorsConfig = Field(default_factory=FactorsConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    random_seed: int = 42

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        p = Path(path)
        raw: dict[str, Any] = yaml.safe_load(p.read_text())
        return cls.model_validate(raw)


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

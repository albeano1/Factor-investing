# Factor Lab

Daily cross-sectional research pipeline for US large caps (S&P 500) using free/public data (`yfinance` + optional CSV panels).

## Quickstart

```bash
cd "Factor investing"
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the full pipeline (downloads data; may take several minutes for a full universe):

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

Artifacts are written to `artifacts/` (parquet panels, metrics JSON, CSV summaries).

## Configuration

See [`config/default.yaml`](config/default.yaml): date range, rebalance frequency, cost bps, universe source, optional **PIT membership** CSV, earnings subset controls, walk-forward stepping / purged CV, multiple-testing flags, optional alternative data CSV.

Richer research defaults (more walk-forward folds, purged CV summary, earnings subset): [`config/research_rich.yaml`](config/research_rich.yaml).

## Point-in-time index membership

Without a `membership_csv`, the universe uses **current** S&P 500 constituents (survivorship bias). Supply a sparse or dense panel `date,ticker,in_universe`; the loader forward-fills per ticker to each rebalance. Details: [`docs/MEMBERSHIP_PIT.md`](docs/MEMBERSHIP_PIT.md).

## Methodology and research ethos

- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — limitations, OOS, costs, regimes, decay, multiple testing.
- [`docs/RESEARCH_ETHOS.md`](docs/RESEARCH_ETHOS.md) — habits: falsify “good” segments, costs, factor zoo discipline.

Each `results.json` includes `research_guardrails` and (when enabled) `multiple_testing` and `purged_cv_folds`.

## Tests

```bash
pytest -q
```

Tests use synthetic panels only (no network).

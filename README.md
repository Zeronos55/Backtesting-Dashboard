# Backtesting Dashboard

Tests whether a combination of **VWAP, moving averages, Bollinger Bands, MACD, KDJ and volume** beats simple baselines out of sample, and shows which indicators add value. Python end to end (pandas, later vectorbt / backtesting.py, Streamlit and Plotly). See the planning doc for scope, costs and the five-phase roadmap.

*A research and learning tool, not financial advice.*

| Phase | Status |
|---|---|
| 1. Data and indicators | **Built, awaiting the manual TradingView check** (see below) |
| 2. Single-stock backtest | Not started |
| 3. Validation (in/out of sample, sweeps, ablation) | Not started |
| 4. Streamlit app | Not started |
| 5. Multi-stock and deploy | Not started |

## Phase 1: data and indicators

```
config/default.yaml            all tickers, dates, thresholds and indicator parameters
src/btdash/
  config.py                    load and validate the YAML config
  data.py                      yfinance download, Parquet/CSV cache, adjusted prices, weekly resample
  checks.py                    missing days, zero-volume bars, extreme gaps, NaNs, bad OHLC
  indicators.py                MA, MACD, KDJ, Bollinger, VWAP, volume vs average
  pipeline.py                  raw cache -> price frame -> indicator frame
  validation.py                independent loop-based reference implementations
notebooks/01_data_and_indicators.ipynb   the walkthrough (downloads, checks, charts, validation)
scripts/validate_indicators.py           reference check + CSV for the TradingView comparison
tests/                                   pytest suite
docs/VALIDATION.md                       how to verify against TradingView, and the result log
```

### Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                          # runs offline, uses synthetic data
jupyter lab notebooks/01_data_and_indicators.ipynb   # first run downloads from Yahoo Finance
```

Downloaded data is cached in `data/cache/` (git-ignored) as one Parquet file per ticker plus a small JSON sidecar recording the requested date range. Re-running the notebook reads the cache; set `REFRESH = True` in the notebook, or delete the files, to download again. The config's `end` date is fixed (not "today") so a rerun reproduces the same dataset.

### Using the code

```python
from btdash import data, pipeline
from btdash.config import load_config

cfg = load_config()                     # config/default.yaml
d = cfg["data"]
raw = data.load_prices(["AAPL", "SPY"], d["start"], d["end"], d["cache_dir"], d["cache_format"])
daily  = pipeline.build_indicator_frame(cfg, raw["AAPL"], "daily")    # EMA20/SMA50/SMA200, MACD, KDJ 9-3-3, ...
weekly = pipeline.build_indicator_frame(cfg, raw["AAPL"], "weekly")   # SMA50/200, KDJ 14-3-3, 20-week volume avg
```

### Indicators and defaults

| Indicator | Daily (swing) | Weekly (long term) | Output columns |
|---|---|---|---|
| MA | EMA 20, SMA 50, SMA 200 | SMA 50, SMA 200 | `ema_20`, `sma_50`, `sma_200` |
| MACD | 12, 26, 9 | 12, 26, 9 | `macd`, `macd_signal`, `macd_hist` |
| KDJ (by hand) | 9, 3, 3 | 14, 3, 3 | `kdj_k`, `kdj_d`, `kdj_j` (`rsv`) |
| Bollinger | 20, 2 | 20, 2 | `bb_lower`, `bb_mid`, `bb_upper`, `bb_width`, `bb_pct` |
| VWAP | anchored to swing low of last 60 bars | last 52 bars | `vwap`, `vwap_anchor` |
| Volume | vs 20-day average | vs 20-week average | `vol_ma`, `vol_ratio`, `vol_above_avg` |

Everything above is a config value; change it in `config/default.yaml`, not in code. All indicators use only data up to each bar (a test truncates the future and checks nothing earlier changes). Prices are dividend- and split-adjusted by default (`price_basis: adjusted`); set `split_only` to match TradingView's default chart.

### Data checks

`checks.run_checks` returns a table of issues and never edits the data: missing days against SPY's trading calendar, holes longer than 5 calendar days, zero-volume bars, NaN or non-positive prices, inconsistent high/low, open gaps over 15%, daily moves over 25%, and short histories. Thresholds are in the config.

### Validation

Two layers, documented in [docs/VALIDATION.md](docs/VALIDATION.md):

1. **Automatic:** every indicator is recomputed with an independent plain-Python reference implementation and hand-calculated fixtures; this is part of `pytest`.
2. **Manual (still to do):** compare the CSV written by `scripts/validate_indicators.py` against TradingView on one stock and record the result in `docs/VALIDATION.md`. The Phase 1 checkpoint is not met until this is done.

### Limitations

* **Survivorship bias.** Yahoo Finance only serves tickers that still trade, so truly delisted companies cannot be included. The ticker list does include names that fell hard (INTC, PFE, BA), but the bias is reduced, not removed.
* **Free data quality.** Yahoo data can have missing or wrong bars and revised adjustments; the checks flag what they can, and the cache keeps a known-good copy.
* **VWAP on daily bars.** A true VWAP needs intraday data. The daily-bar versions here (period reset, fixed anchor, swing anchor) use the typical price (H+L+C)/3, so they approximate the real thing.
* **KDJ is not standardised.** The convention used is written out in [docs/VALIDATION.md](docs/VALIDATION.md); other platforms may differ.
* **US stocks only.** Bursa Malaysia is out of scope.

# Phase 1 validation: indicators vs a charting platform

The Phase 1 checkpoint in the planning doc is: *indicator values match a charting platform (e.g. TradingView) on one stock.*

There are two layers. Layer 1 is automatic and already part of the test suite. Layer 2 needs a person with a TradingView account (free is enough) and is **not yet done**.

## Layer 1: independent reference implementation (automatic)

`src/btdash/validation.py` recomputes every indicator from the textbook formulas in plain Python loops, with no pandas rolling/ewm and no pandas-ta. `scripts/validate_indicators.py` and the last notebook section compare it with the library output; `tests/test_indicators.py` does the same on synthetic data, plus hand-calculated fixtures (e.g. KDJ on four bars, Bollinger on the classic mean 5 / sd 2 example, VWAP with known volumes) and a no-look-ahead test.

What this proves: the pandas / pandas-ta calls are wired with the right parameters and the hand-coded KDJ and VWAP follow the stated formulas.
What it does not prove: that another platform uses the same conventions. That is layer 2.

Run it on real data (needs network access to Yahoo Finance the first time):

```bash
python scripts/validate_indicators.py --ticker AAPL --timeframe daily
```

## Layer 2: manual comparison with TradingView (TO DO)

The script writes `validation_output/<TICKER>_<timeframe>_tradingview_check.csv` with the last 30 bars. It uses `price_basis: split_only` (config `validation` section) because **TradingView's default chart is split-adjusted but not dividend-adjusted**. If you would rather compare dividend-adjusted values, run with `--basis adjusted` and switch on "Adjust data for dividends" under chart Settings, Symbol.

1. Open the same ticker on TradingView, timeframe **1D** (or 1W for `--timeframe weekly`). Make sure the cached data reaches the same last date, otherwise compare on a date both have.
2. Add the indicators with these settings and read values by hovering a bar:

| Ours (column) | TradingView indicator | Settings | Notes |
|---|---|---|---|
| `ema_20` | Moving Average Exponential | length 20, source close | EMA seeding differs slightly; the gap vanishes after a few hundred bars |
| `sma_50`, `sma_200` | Moving Average (Simple) | length 50 / 200 | Should match to the displayed decimals |
| `macd`, `macd_signal`, `macd_hist` | MACD | 12, 26, 9, source close, **SMA off, EMA on** for both oscillator and signal | Same seeding remark as EMA |
| `bb_lower/mid/upper` | Bollinger Bands | length 20, mult 2, basis SMA, source close | TradingView uses the population standard deviation, as we do |
| `vol_ma` | Volume with its MA | MA length 20 | Includes the current bar |
| `kdj_k/d/j` | No built-in. Use a community "KDJ" script | 9, 3, 3 | See the KDJ note below |
| `vwap` | Anchored VWAP drawing tool | anchor on the date in column `vwap_anchor`, source hlc3 | TradingView's built-in VWAP resets each intraday session and is meaningless on daily bars |

3. Compare the last 3 to 5 bars for every column. Record the result in the table at the bottom of this file.

### KDJ note

KDJ is not standardised. Our version (the planning doc's 9-period stochastic RSV with 3/3 smoothing):

```
RSV = 100 * (close - lowest low 9) / (highest high 9 - lowest low 9)
K = 2/3 * K_prev + 1/3 * RSV      D = 2/3 * D_prev + 1/3 * K      J = 3K - 2D      (K and D start at 50)
```

This is the recursive-average convention common on Chinese-market platforms. TradingView community scripts differ: some seed with 50, some with the first RSV, and a few use a plain SMA instead of the recursive average, which gives visibly different lines. Pick a script that states `K = RMA/SMA(RSV, 3)` with an initial value of 50, or compare K and D to another platform whose KDJ definition you have checked. If K, D and J are off by a stable amount after a few hundred bars, check the script's smoothing type before suspecting our code.

### Expected differences that are not bugs

* **Price basis.** Dividend-adjusted vs unadjusted closes shift every level slightly. Use the same basis on both sides.
* **Partial last bar.** A weekly bar that is still forming is a partial week on both platforms; compare a completed week.
* **Warm-up.** EMA, MACD and KDJ depend on their starting values; they converge after enough bars. Compare recent bars, not the first months of history.
* **Data vendor.** TradingView's feed and Yahoo Finance can differ by a cent on some bars and in volume (consolidated vs primary-exchange volume). Volume-based columns (`vol_ma`, `vwap`) are the most likely to differ by a small percentage.

### Result log

| Date | Ticker / timeframe | Basis | Indicator | Matches? | Notes |
|---|---|---|---|---|---|
| _not yet done_ | | | | | |

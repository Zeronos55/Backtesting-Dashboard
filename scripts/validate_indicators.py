#!/usr/bin/env python
"""Validate the indicators on one stock and write a sheet for the manual TradingView comparison.

    python scripts/validate_indicators.py [--config config/default.yaml] [--ticker AAPL] [--timeframe daily]

Step 1 (automatic): recompute every indicator with independent loop-based reference code
        (btdash.validation) and require agreement to the config tolerance.
Step 2 (manual):    open validation_output/<TICKER>_<timeframe>_tradingview_check.csv and compare the
        last rows against the same bars on TradingView. See docs/VALIDATION.md.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from btdash import data, pipeline  # noqa: E402
from btdash.config import REPO_ROOT, indicator_params, load_config  # noqa: E402
from btdash.validation import validate_against_reference  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--ticker", default=None)
    ap.add_argument("--timeframe", choices=["daily", "weekly"], default=None)
    ap.add_argument("--basis", choices=["adjusted", "split_only"], default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "validation_output"))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config)
    v = cfg["validation"]
    ticker = args.ticker or v["ticker"]
    timeframe = args.timeframe or v["timeframe"]
    basis = args.basis or v["price_basis"]
    d = cfg["data"]

    raw = data.load_prices([ticker], d["start"], d["end"], d["cache_dir"], d["cache_format"])
    if ticker not in raw:
        print(f"Could not load {ticker} (no cache and download failed).", file=sys.stderr)
        return 2

    frame = pipeline.build_indicator_frame(cfg, raw[ticker], timeframe, basis)
    params = indicator_params(cfg, timeframe)
    report = validate_against_reference(frame, params, v["tolerance"]["abs"], v["tolerance"]["rel"])
    print(f"\nReference check for {ticker} ({timeframe}, price basis = {basis}, {len(frame)} bars)\n")
    print(report.to_string(index=False))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = frame.tail(int(v["export_rows"])).copy()
    sheet = sheet.drop(columns=[c for c in ("rsv", "vol_above_avg") if c in sheet.columns])
    path = out_dir / f"{ticker}_{timeframe}_tradingview_check.csv"
    sheet.round(4).to_csv(path)
    print(f"\nWrote {path}\nNext: compare it with TradingView by hand (docs/VALIDATION.md).")
    print(f"Price basis '{basis}': " + (
        "TradingView default (split-adjusted only). Leave 'Adjust data for dividends' OFF in TradingView."
        if basis == "split_only" else "dividend-adjusted. Switch 'Adjust data for dividends' ON in TradingView."))
    return 0 if report["pass"].all() else 1


if __name__ == "__main__":
    raise SystemExit(main())

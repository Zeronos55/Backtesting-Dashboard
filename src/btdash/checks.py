"""Data-quality checks run before any backtest: missing days, zero-volume bars, extreme gaps.

``run_checks`` never changes the data. It returns a table of issues so a person can look at
each one (a 20% gap may be a real earnings move, not an error).
"""
from __future__ import annotations

from typing import Any

import pandas as pd

ISSUE_COLUMNS = ["ticker", "check", "severity", "date", "detail"]


class DataCheckError(RuntimeError):
    """Raised by ``run_checks`` when issues at or above the configured severity are found."""


def _issue(ticker: str, check: str, severity: str, date, detail: str) -> dict[str, Any]:
    return {"ticker": ticker, "check": check, "severity": severity, "date": date, "detail": detail}


def check_ticker(
    ticker: str,
    raw: pd.DataFrame,
    reference_index: pd.DatetimeIndex | None,
    cfg_checks: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return a list of issue dicts for one ticker's raw frame (see data.RAW_COLUMNS)."""
    issues: list[dict[str, Any]] = []
    if raw.empty:
        return [_issue(ticker, "no_data", "error", pd.NaT, "No rows.")]

    # --- structure
    if len(raw) < cfg_checks["min_history_bars"]:
        issues.append(_issue(ticker, "short_history", "warning", raw.index[0], f"Only {len(raw)} bars."))
    if not raw.index.is_monotonic_increasing:
        issues.append(_issue(ticker, "unsorted_index", "error", pd.NaT, "Dates are not sorted."))
    for d in raw.index[raw.index.duplicated()]:
        issues.append(_issue(ticker, "duplicate_date", "error", d, "Duplicate bar."))

    # --- NaNs and impossible prices
    for col in ("open", "high", "low", "close", "adj_close"):
        for d in raw.index[raw[col].isna()]:
            issues.append(_issue(ticker, "nan_price", "error", d, f"{col} is NaN."))
        for d in raw.index[raw[col] <= 0]:
            issues.append(_issue(ticker, "non_positive_price", "error", d, f"{col} <= 0."))
    for d in raw.index[raw["volume"].isna()]:
        issues.append(_issue(ticker, "nan_volume", "error", d, "volume is NaN."))
    bad_range = (raw["high"] < raw[["open", "close", "low"]].max(axis=1)) | (raw["low"] > raw[["open", "close", "high"]].min(axis=1))
    for d in raw.index[bad_range.fillna(False)]:
        issues.append(_issue(ticker, "ohlc_inconsistent", "error", d, "High/low do not bracket open and close."))

    # --- zero-volume bars
    for d in raw.index[raw["volume"] == 0]:
        issues.append(_issue(ticker, "zero_volume", "warning", d, "Volume is 0 (volume-based signals are unreliable)."))

    # --- missing days vs the benchmark's trading calendar
    if reference_index is not None and len(reference_index):
        window = reference_index[(reference_index >= raw.index[0]) & (reference_index <= raw.index[-1])]
        missing = window.difference(raw.index)
        for d in missing:
            issues.append(_issue(ticker, "missing_day", "warning", d, "Benchmark traded this day; ticker has no bar."))

    # --- holes between consecutive bars (catches gaps even without a reference calendar)
    spans = raw.index.to_series().diff().dt.days
    for d in spans.index[spans > cfg_checks["max_gap_calendar_days"]]:
        issues.append(_issue(ticker, "long_hole", "warning", d, f"{int(spans.loc[d])} calendar days since previous bar."))

    # --- extreme price moves (flagged for review, never removed)
    prev_close = raw["adj_close"].shift(1)
    # open vs previous close, on the same adjusted scale
    factor = raw["adj_close"] / raw["close"]
    gap = (raw["open"] * factor) / prev_close - 1.0
    for d in gap.index[gap.abs() > cfg_checks["extreme_gap_pct"]]:
        issues.append(_issue(ticker, "extreme_gap", "warning", d, f"Open is {gap.loc[d]:+.1%} vs previous close."))
    ret = raw["adj_close"] / prev_close - 1.0
    for d in ret.index[ret.abs() > cfg_checks["extreme_return_pct"]]:
        issues.append(_issue(ticker, "extreme_return", "warning", d, f"Close-to-close move of {ret.loc[d]:+.1%}."))
    return issues


def run_checks(
    prices: dict[str, pd.DataFrame],
    benchmark: str | None,
    cfg_checks: dict[str, Any],
    raise_on_fail: bool = False,
) -> pd.DataFrame:
    """Run every check on every ticker. Returns a DataFrame with ISSUE_COLUMNS (empty if all clean).

    The benchmark's own dates are the reference trading calendar. With ``raise_on_fail`` the
    function raises DataCheckError if any issue reaches ``cfg_checks['fail_on']`` severity.
    """
    reference = prices[benchmark].index if benchmark in prices else None
    rows: list[dict[str, Any]] = []
    for ticker, raw in prices.items():
        rows.extend(check_ticker(ticker, raw, None if ticker == benchmark else reference, cfg_checks))
    report = pd.DataFrame(rows, columns=ISSUE_COLUMNS)
    if raise_on_fail:
        fail_on = cfg_checks.get("fail_on", "error")
        levels = {"error": ["error"], "warning": ["error", "warning"], "never": []}[fail_on]
        bad = report[report["severity"].isin(levels)]
        if len(bad):
            raise DataCheckError(f"{len(bad)} data issue(s) at severity {levels}:\n{bad.head(20).to_string(index=False)}")
    return report


def summarise(report: pd.DataFrame) -> pd.DataFrame:
    """Count issues per ticker and check type (a quick overview table for the notebook)."""
    if report.empty:
        return pd.DataFrame()
    return report.pivot_table(index="ticker", columns="check", values="date", aggfunc="count", fill_value=0)

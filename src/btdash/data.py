"""Download daily OHLCV with yfinance, cache it locally, and prepare price frames.

Raw cached frame (one per ticker), index = trading date (tz-naive, named ``date``):
    open, high, low, close, adj_close, volume
``close`` is split-adjusted only; ``adj_close`` also includes dividends (Yahoo's Adj Close).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

log = logging.getLogger(__name__)

RAW_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
OHLCV = ["open", "high", "low", "close", "volume"]

_YF_RENAME = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


# --------------------------------------------------------------------------- download
def download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download one ticker from Yahoo Finance. ``end`` is inclusive (yfinance's own end is exclusive)."""
    import yfinance as yf  # imported lazily so the rest of the package works offline

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        ticker,
        start=str(start),
        end=end_exclusive,
        auto_adjust=False,  # keep Close and Adj Close separately
        actions=False,
        progress=False,
        threads=False,
    )
    return normalise_yfinance_frame(raw)


def normalise_yfinance_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn a yfinance result into the project's raw schema (lower-case columns, clean index)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=RAW_COLUMNS, index=pd.DatetimeIndex([], name="date"))
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance returns (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=_YF_RENAME)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"yfinance result is missing columns: {missing}")
    df = df[RAW_COLUMNS].astype("float64")
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize().rename("date")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


# --------------------------------------------------------------------------- cache
def _paths(cache_dir: str | Path, ticker: str, fmt: str) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir)
    return cache_dir / f"{ticker.upper()}.{fmt}", cache_dir / f"{ticker.upper()}.meta.json"


def write_cache(df: pd.DataFrame, ticker: str, start: str, end: str, cache_dir: str | Path, fmt: str = "parquet") -> Path:
    """Write the frame plus a small sidecar recording the date range that was requested."""
    data_path, meta_path = _paths(cache_dir, ticker, fmt)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(data_path)
    elif fmt == "csv":
        df.to_csv(data_path)
    else:
        raise ValueError("fmt must be 'parquet' or 'csv'")
    meta = {
        "ticker": ticker.upper(),
        "requested_start": str(start),
        "requested_end": str(end),
        "rows": int(len(df)),
        "first_bar": str(df.index.min().date()) if len(df) else None,
        "last_bar": str(df.index.max().date()) if len(df) else None,
        "downloaded_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "source": "yfinance (auto_adjust=False)",
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return data_path


def read_cache(ticker: str, start: str, end: str, cache_dir: str | Path, fmt: str = "parquet") -> pd.DataFrame | None:
    """Return the cached frame sliced to [start, end] if the cache covers that request, else None."""
    data_path, meta_path = _paths(cache_dir, ticker, fmt)
    if not data_path.exists() or not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    if pd.Timestamp(meta["requested_start"]) > pd.Timestamp(start) or pd.Timestamp(meta["requested_end"]) < pd.Timestamp(end):
        return None  # cache was built for a narrower window
    if fmt == "parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path, index_col="date", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index).rename("date")
    return df.loc[pd.Timestamp(start): pd.Timestamp(end)]


def load_prices(
    tickers: Iterable[str],
    start: str,
    end: str,
    cache_dir: str | Path,
    fmt: str = "parquet",
    refresh: bool = False,
    downloader: Callable[[str, str, str], pd.DataFrame] = download_ticker,
) -> dict[str, pd.DataFrame]:
    """Return {ticker: raw frame}, using the local cache unless ``refresh`` or the cache is too narrow.

    A ticker that fails to download or returns nothing is skipped with a warning, so one bad
    symbol does not stop the run; callers can compare the result keys against the request.
    """
    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = None if refresh else read_cache(ticker, start, end, cache_dir, fmt)
        if df is None:
            try:
                df = downloader(ticker, start, end)
            except Exception as exc:  # network / yfinance errors vary widely
                log.warning("Download failed for %s: %s", ticker, exc)
                continue
            if df.empty:
                log.warning("No data returned for %s", ticker)
                continue
            write_cache(df, ticker, start, end, cache_dir, fmt)
            log.info("Downloaded %s (%d bars)", ticker, len(df))
        out[ticker] = df
    return out


# --------------------------------------------------------------------------- price frames
def to_price_frame(raw: pd.DataFrame, basis: str = "adjusted") -> pd.DataFrame:
    """Build the open/high/low/close/volume frame the indicators run on.

    ``adjusted``: scale open/high/low/close by Adj Close / Close so splits AND dividends do not
    create false signals (planning doc). Volume is left as downloaded.
    ``split_only``: use Yahoo's Close as is (split-adjusted). This is TradingView's default view.
    """
    if basis not in ("adjusted", "split_only"):
        raise ValueError("basis must be 'adjusted' or 'split_only'")
    df = raw[RAW_COLUMNS].copy()
    if basis == "split_only":
        return df[OHLCV]
    factor = df["adj_close"] / df["close"]
    out = pd.DataFrame(
        {
            "open": df["open"] * factor,
            "high": df["high"] * factor,
            "low": df["low"] * factor,
            "close": df["adj_close"],
            "volume": df["volume"],
        },
        index=df.index,
    )
    return out


def resample_ohlcv(df: pd.DataFrame, rule: str = "W-FRI") -> pd.DataFrame:
    """Resample a price frame (open/high/low/close/volume) to a coarser bar, e.g. weekly.

    open = first, high = max, low = min, close = last, volume = sum. Bars are labelled with the
    period end. Periods with no trading days are dropped. The last bar may be a partial period.
    """
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = df.resample(rule, label="right", closed="right").agg(agg)
    out = out.dropna(subset=["open", "high", "low", "close"])
    # Label with the last actual trading day in the period (holiday weeks end on Thursday).
    last_day = df.index.to_series().resample(rule, label="right", closed="right").max().dropna()
    out.index = pd.DatetimeIndex(last_day.loc[out.index].values, name="date")
    return out

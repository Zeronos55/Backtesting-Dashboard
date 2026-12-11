"""Glue used by the notebook, the validation script and (later) the backtester and Streamlit app."""
from __future__ import annotations

from typing import Any

import pandas as pd

from . import data, indicators
from .config import indicator_params


def build_price_frame(cfg: dict[str, Any], raw: pd.DataFrame, timeframe: str = "daily", basis: str | None = None) -> pd.DataFrame:
    """Raw cached frame -> open/high/low/close/volume frame at the requested timeframe and price basis."""
    basis = basis or cfg["data"]["price_basis"]
    prices = data.to_price_frame(raw, basis)
    if timeframe == "weekly":
        prices = data.resample_ohlcv(prices, cfg["weekly"]["rule"])
    elif timeframe != "daily":
        raise ValueError("timeframe must be 'daily' or 'weekly'")
    return prices


def build_indicator_frame(cfg: dict[str, Any], raw: pd.DataFrame, timeframe: str = "daily", basis: str | None = None) -> pd.DataFrame:
    """Raw cached frame -> prices plus all six indicators, using the config's parameters."""
    prices = build_price_frame(cfg, raw, timeframe, basis)
    return indicators.compute_indicators(prices, indicator_params(cfg, timeframe))

"""Load and validate the YAML config. All tunable numbers live in config/default.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"

_REQUIRED_TOP = ("data", "checks", "weekly", "indicators", "validation")
_INDICATOR_KEYS = ("ma", "macd", "kdj", "bollinger", "vwap", "volume")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config, check its shape, and resolve relative paths against the repo root."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    validate_config(cfg)
    cache_dir = Path(cfg["data"]["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = REPO_ROOT / cache_dir
    cfg["data"]["cache_dir"] = str(cache_dir)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    """Raise ValueError with a readable message if the config is malformed."""
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a mapping at the top level.")
    for key in _REQUIRED_TOP:
        if key not in cfg:
            raise ValueError(f"Config is missing the '{key}' section.")

    data = cfg["data"]
    for key in ("tickers", "benchmark", "start", "end", "cache_dir", "cache_format", "price_basis"):
        if key not in data:
            raise ValueError(f"Config data section is missing '{key}'.")
    if not data["tickers"]:
        raise ValueError("data.tickers must not be empty.")
    if data["cache_format"] not in ("parquet", "csv"):
        raise ValueError("data.cache_format must be 'parquet' or 'csv'.")
    if data["price_basis"] not in ("adjusted", "split_only"):
        raise ValueError("data.price_basis must be 'adjusted' or 'split_only'.")
    if str(data["start"]) >= str(data["end"]):
        raise ValueError("data.start must be before data.end.")

    for timeframe in ("daily", "weekly"):
        block = cfg["indicators"].get(timeframe)
        if block is None:
            raise ValueError(f"indicators.{timeframe} is missing.")
        for key in _INDICATOR_KEYS:
            if key not in block:
                raise ValueError(f"indicators.{timeframe}.{key} is missing.")
        for ma in block["ma"]:
            if ma.get("kind") not in ("ema", "sma") or int(ma.get("length", 0)) < 1:
                raise ValueError(f"indicators.{timeframe}.ma entries need kind ema|sma and length >= 1.")
        if block["macd"]["fast"] >= block["macd"]["slow"]:
            raise ValueError(f"indicators.{timeframe}.macd: fast must be smaller than slow.")
        if block["vwap"].get("mode") not in ("daily", "period", "anchored", "swing_low", "swing_high"):
            raise ValueError(f"indicators.{timeframe}.vwap.mode is not recognised.")


def indicator_params(cfg: dict[str, Any], timeframe: str) -> dict[str, Any]:
    """Return the indicator parameter block for 'daily' or 'weekly'."""
    if timeframe not in ("daily", "weekly"):
        raise ValueError("timeframe must be 'daily' or 'weekly'.")
    return cfg["indicators"][timeframe]

import numpy as np
import pandas as pd
import pytest

from btdash.config import load_config


def make_ohlcv(n: int = 600, seed: int = 0, start: str = "2018-01-01") -> pd.DataFrame:
    """Synthetic random-walk OHLCV in the project's price-frame format (used for tests only)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="date")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def make_raw(n: int = 600, seed: int = 0, start: str = "2018-01-01") -> pd.DataFrame:
    """Synthetic frame in the cached raw schema (adds adj_close)."""
    df = make_ohlcv(n, seed, start)
    df["adj_close"] = df["close"] * 0.98  # pretend dividends make adjusted prices lower
    return df[["open", "high", "low", "close", "adj_close", "volume"]]


@pytest.fixture
def ohlcv():
    return make_ohlcv()


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture(scope="session")
def cfg():
    return load_config()

import numpy as np
import pandas as pd
import pytest

from btdash import data
from conftest import make_ohlcv, make_raw


def _yf_like(raw, multiindex=False, tz=False):
    df = raw.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "adj_close": "Adj Close", "volume": "Volume"})
    df.index = df.index.rename("Date")
    if tz:
        df.index = df.index.tz_localize("America/New_York")
    if multiindex:
        df.columns = pd.MultiIndex.from_product([df.columns, ["AAPL"]])
    return df


@pytest.mark.parametrize("multiindex,tz", [(False, False), (True, False), (False, True)])
def test_normalise_yfinance_frame(raw, multiindex, tz):
    out = data.normalise_yfinance_frame(_yf_like(raw, multiindex, tz))
    assert list(out.columns) == data.RAW_COLUMNS
    assert out.index.name == "date" and out.index.tz is None
    pd.testing.assert_frame_equal(out, raw.astype("float64"), check_freq=False)


def test_normalise_empty():
    assert data.normalise_yfinance_frame(pd.DataFrame()).empty


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_cache_round_trip(raw, tmp_path, fmt):
    data.write_cache(raw, "aapl", "2018-01-01", "2020-06-30", tmp_path, fmt)
    back = data.read_cache("AAPL", "2018-01-01", "2020-06-30", tmp_path, fmt)
    pd.testing.assert_frame_equal(back, raw.loc["2018-01-01":"2020-06-30"], check_freq=False, atol=1e-9)


def test_cache_is_used_and_narrow_cache_triggers_redownload(raw, tmp_path):
    calls = []

    def fake(ticker, start, end):
        calls.append((ticker, start, end))
        return raw

    kw = dict(cache_dir=tmp_path, fmt="parquet", downloader=fake)
    data.load_prices(["AAPL"], "2018-01-01", "2020-01-01", **kw)
    data.load_prices(["AAPL"], "2018-01-01", "2020-01-01", **kw)          # hit
    data.load_prices(["AAPL"], "2018-06-01", "2019-06-01", **kw)          # covered by cache -> hit
    assert len(calls) == 1
    data.load_prices(["AAPL"], "2017-01-01", "2020-01-01", **kw)          # earlier start -> miss
    data.load_prices(["AAPL"], "2018-01-01", "2020-01-01", refresh=True, **kw)
    assert len(calls) == 3


def test_failed_and_empty_downloads_are_skipped(raw, tmp_path):
    def fake(ticker, start, end):
        if ticker == "BAD":
            raise RuntimeError("boom")
        if ticker == "EMPTY":
            return raw.iloc[0:0]
        return raw

    out = data.load_prices(["AAPL", "BAD", "EMPTY"], "2018-01-01", "2020-01-01", tmp_path, downloader=fake)
    assert list(out) == ["AAPL"]


def test_adjusted_price_frame_scales_ohlc_by_adj_factor():
    idx = pd.bdate_range("2020-01-01", periods=3, name="date")
    raw = pd.DataFrame(
        {"open": [10.0, 20, 30], "high": [11.0, 22, 33], "low": [9.0, 18, 27], "close": [10.0, 20, 30],
         "adj_close": [5.0, 10, 15], "volume": [100.0, 200, 300]}, index=idx)
    adj = data.to_price_frame(raw, "adjusted")
    assert adj["close"].tolist() == [5, 10, 15]
    assert adj["open"].tolist() == [5, 10, 15] and adj["high"].tolist() == [5.5, 11, 16.5]
    assert adj["volume"].tolist() == [100, 200, 300]
    split = data.to_price_frame(raw, "split_only")
    assert split["close"].tolist() == [10, 20, 30]
    with pytest.raises(ValueError):
        data.to_price_frame(raw, "bogus")


def test_weekly_resample_aggregation():
    df = make_ohlcv(60)
    wk = data.resample_ohlcv(df, "W-FRI")
    first_week = df.loc[: wk.index[0]]
    assert wk.iloc[0]["open"] == first_week["open"].iloc[0]
    assert wk.iloc[0]["close"] == first_week["close"].iloc[-1]
    assert wk.iloc[0]["high"] == first_week["high"].max()
    assert wk.iloc[0]["low"] == first_week["low"].min()
    assert wk.iloc[0]["volume"] == first_week["volume"].sum()
    assert np.isclose(wk["volume"].sum(), df["volume"].sum())
    assert len(wk) == len(df) // 5 or len(wk) == len(df) // 5 + 1


def test_weekly_resample_labels_holiday_week_with_last_trading_day():
    idx = pd.DatetimeIndex(["2020-04-06", "2020-04-07", "2020-04-08", "2020-04-09",   # Good Friday week
                            "2020-04-13", "2020-04-14"], name="date")
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0}, index=idx)
    wk = data.resample_ohlcv(df, "W-FRI")
    assert list(wk.index) == [pd.Timestamp("2020-04-09"), pd.Timestamp("2020-04-14")]
    assert wk["volume"].tolist() == [40.0, 20.0]

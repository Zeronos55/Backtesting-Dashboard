import numpy as np
import pandas as pd
import pytest

from btdash import checks
from conftest import make_raw


@pytest.fixture
def cc(cfg):
    return cfg["checks"]


def _kinds(report, ticker=None):
    r = report if ticker is None else report[report.ticker == ticker]
    return set(r["check"])


def test_clean_synthetic_data_has_no_errors(cc):
    spy, aapl = make_raw(seed=1), make_raw(seed=2)
    rep = checks.run_checks({"SPY": spy, "AAPL": aapl}, "SPY", cc)
    assert not (rep["severity"] == "error").any()
    assert not {"missing_day", "zero_volume", "extreme_gap"} & _kinds(rep)


def test_missing_days_are_found_against_benchmark(cc):
    spy = make_raw(seed=1)
    aapl = spy.drop(spy.index[[100, 101, 300]])
    rep = checks.run_checks({"SPY": spy, "AAPL": aapl}, "SPY", cc)
    missing = rep[rep["check"] == "missing_day"]
    assert list(missing["date"]) == list(spy.index[[100, 101, 300]])
    assert (rep["check"] == "long_hole").sum() == 0      # 2-day hole is under the 5-day threshold


def test_ticker_listed_later_than_benchmark_is_not_flagged_missing(cc):
    spy = make_raw(seed=1)
    late = spy.iloc[200:]
    rep = checks.run_checks({"SPY": spy, "NEW": late}, "SPY", cc)
    assert "missing_day" not in _kinds(rep, "NEW")


def test_long_hole(cc):
    spy = make_raw(seed=1)
    aapl = spy.drop(spy.index[200:210])
    rep = checks.run_checks({"SPY": spy, "AAPL": aapl}, "SPY", cc)
    assert "long_hole" in _kinds(rep, "AAPL")


def test_zero_volume_and_nan_and_bad_ohlc(cc):
    df = make_raw(seed=3)
    df.iloc[10, df.columns.get_loc("volume")] = 0
    df.iloc[20, df.columns.get_loc("close")] = np.nan
    df.iloc[30, df.columns.get_loc("high")] = df.iloc[30]["low"] - 1   # high below low
    rep = checks.run_checks({"X": df}, None, cc)
    assert {"zero_volume", "nan_price", "ohlc_inconsistent"} <= _kinds(rep)
    assert rep[rep["check"] == "zero_volume"]["date"].iloc[0] == df.index[10]


def test_extreme_gap_and_return(cc):
    df = make_raw(seed=4)
    pos = 50
    for col in ("open", "high", "low", "close", "adj_close"):
        df.iloc[pos:, df.columns.get_loc(col)] *= 0.6          # -40% overnight, held afterwards
    rep = checks.run_checks({"X": df}, None, cc)
    gaps = rep[rep["check"] == "extreme_gap"]
    assert list(gaps["date"]) == [df.index[pos]]
    assert "extreme_return" in _kinds(rep)


def test_short_history_and_empty(cc):
    rep = checks.run_checks({"X": make_raw(100), "E": make_raw(5).iloc[0:0]}, None, cc)
    assert "short_history" in _kinds(rep, "X") and "no_data" in _kinds(rep, "E")


def test_raise_on_fail_levels(cc):
    df = make_raw(seed=3)
    df.iloc[20, df.columns.get_loc("close")] = np.nan
    with pytest.raises(checks.DataCheckError):
        checks.run_checks({"X": df}, None, cc, raise_on_fail=True)
    ok = make_raw(seed=3)
    ok.iloc[10, ok.columns.get_loc("volume")] = 0       # warning only
    checks.run_checks({"X": ok}, None, cc, raise_on_fail=True)   # fail_on=error -> no raise
    with pytest.raises(checks.DataCheckError):
        checks.run_checks({"X": ok}, None, {**cc, "fail_on": "warning"}, raise_on_fail=True)


def test_summarise(cc):
    df = make_raw(seed=3)
    df.iloc[10, df.columns.get_loc("volume")] = 0
    rep = checks.run_checks({"X": df}, None, cc)
    assert checks.summarise(rep).loc["X", "zero_volume"] == 1
    assert checks.summarise(rep.iloc[0:0]).empty

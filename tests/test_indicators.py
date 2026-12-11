import numpy as np
import pandas as pd
import pytest

from btdash import indicators as ind
from btdash import validation as val
from btdash.config import indicator_params
from conftest import make_ohlcv


def _s(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


# ---------------------------------------------------------------- hand-computed fixtures
def test_sma_and_ema_hand_values():
    s = _s([1, 2, 3, 4, 5, 6])
    assert ind.moving_average(s, "sma", 3).tolist()[2:] == pytest.approx([2, 3, 4, 5])
    ema = ind.moving_average(s, "ema", 3)               # seed = SMA(1,2,3) = 2, alpha = 0.5
    assert np.isnan(ema.iloc[:2]).all()
    assert ema.iloc[2:].tolist() == pytest.approx([2.0, 3.0, 4.0, 5.0])
    with pytest.raises(ValueError):
        ind.moving_average(s, "wma", 3)


def test_bollinger_hand_values():
    s = _s([2, 4, 4, 4, 5, 5, 7, 9])                    # classic population-sd example: mean 5, sd 2
    bb = ind.bollinger(s, 8, 2.0)
    assert bb["bb_mid"].iloc[-1] == pytest.approx(5.0)
    assert bb["bb_upper"].iloc[-1] == pytest.approx(9.0)
    assert bb["bb_lower"].iloc[-1] == pytest.approx(1.0)
    assert bb["bb_width"].iloc[-1] == pytest.approx(8 / 5)
    assert bb["bb_pct"].iloc[-1] == pytest.approx(1.0)  # close 9 sits on the upper band


def test_bollinger_flat_series_has_zero_width_and_nan_pct():
    bb = ind.bollinger(_s([5.0] * 30), 20, 2.0)
    assert bb["bb_width"].iloc[-1] == 0 and np.isnan(bb["bb_pct"].iloc[-1])


def test_kdj_hand_values():
    idx = pd.bdate_range("2020-01-01", periods=4)
    h, l, c = (pd.Series(v, index=idx, dtype=float) for v in ([10, 11, 12, 13], [8, 9, 10, 11], [9, 10, 11, 12]))
    out = ind.kdj(h, l, c, length=3, k_smooth=3, d_smooth=3, seed=50)
    assert out["kdj_k"].isna().tolist() == [True, True, False, False]
    # bar 3: RSV = (11-8)/(12-8) = 75 -> K = 2/3*50 + 75/3 = 58.3333, D = 2/3*50 + K/3 = 52.7778
    assert out["rsv"].iloc[2] == pytest.approx(75.0)
    assert out["kdj_k"].iloc[2] == pytest.approx(58.33333333)
    assert out["kdj_d"].iloc[2] == pytest.approx(52.77777778)
    assert out["kdj_j"].iloc[2] == pytest.approx(69.44444444)
    # bar 4: RSV = (12-9)/(13-9) = 75
    assert out["kdj_k"].iloc[3] == pytest.approx(63.88888889)
    assert out["kdj_d"].iloc[3] == pytest.approx(56.48148148)
    assert out["kdj_j"].iloc[3] == pytest.approx(78.7037037)


def test_kdj_bounds_and_flat_window():
    df = make_ohlcv(400)
    out = ind.kdj(df["high"], df["low"], df["close"])
    assert out["rsv"].dropna().between(0, 100).all()
    assert out["kdj_k"].dropna().between(0, 100).all() and out["kdj_d"].dropna().between(0, 100).all()
    flat = _s([10.0] * 12)
    f = ind.kdj(flat, flat, flat, length=5)
    assert (f["kdj_k"].dropna() == 50).all() and (f["kdj_j"].dropna() == 50).all()   # neutral when no range


def test_kdj_pegged_at_top_pushes_k_toward_100():
    idx = pd.bdate_range("2020-01-01", periods=60)
    c = pd.Series(np.arange(60, dtype=float) + 10, index=idx)           # new high every bar -> RSV = 100
    out = ind.kdj(c + 0.5, c - 0.5, c + 0.5)
    assert out["kdj_k"].iloc[-1] > 99 and out["kdj_j"].iloc[-1] > out["kdj_k"].iloc[-1] > out["kdj_d"].iloc[-1]


def test_vwap_period_hand_values():
    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04"])
    df = pd.DataFrame({"high": [11.0, 13, 21, 23], "low": [9.0, 11, 19, 21], "close": [10.0, 12, 20, 22],
                       "volume": [100.0, 300, 100, 100]}, index=idx)    # typical price = close here
    out = ind.vwap(df, "period", period="M")["vwap"]
    assert out.tolist() == pytest.approx([10.0, (10 * 100 + 12 * 300) / 400, 20.0, 21.0])


def test_vwap_anchored_hand_values():
    idx = pd.bdate_range("2020-01-01", periods=4)
    df = pd.DataFrame({"high": [2.0, 4, 6, 8], "low": [2.0, 4, 6, 8], "close": [2.0, 4, 6, 8], "volume": [1.0, 1, 1, 3]}, index=idx)
    out = ind.vwap(df, "anchored", anchor=idx[1])["vwap"]
    assert np.isnan(out.iloc[0])
    assert out.iloc[1:].tolist() == pytest.approx([4.0, 5.0, (4 + 6 + 24) / 5])


def test_vwap_swing_low_anchors_on_lowest_low():
    idx = pd.bdate_range("2020-01-01", periods=6)
    low = [5.0, 3, 4, 6, 7, 8]
    df = pd.DataFrame({"high": [x + 1 for x in low], "low": low, "close": [x + 0.5 for x in low], "volume": [1.0] * 6}, index=idx)
    out = ind.vwap(df, "swing_low", lookback=4)
    assert out["vwap_anchor"].iloc[3] == idx[1]            # lowest low (3) is bar 1 within bars 0..3
    tp = (df["high"] + df["low"] + df["close"]) / 3
    assert out["vwap"].iloc[3] == pytest.approx(tp.iloc[1:4].mean())
    assert out["vwap_anchor"].iloc[5] == idx[2]            # window bars 2..5, lowest low is bar 2
    assert out["vwap"].iloc[:3].isna().all()


def test_vwap_daily_mode_and_bad_mode():
    df = make_ohlcv(10)
    assert ind.vwap(df, "daily")["vwap"].iloc[0] == pytest.approx((df["high"] + df["low"] + df["close"]).iloc[0] / 3)
    with pytest.raises(ValueError):
        ind.vwap(df, "nope")


def test_volume_vs_average():
    v = _s([10, 10, 10, 10, 50])
    out = ind.volume_vs_average(v, 5)
    assert out["vol_ma"].iloc[-1] == 18 and out["vol_ratio"].iloc[-1] == pytest.approx(50 / 18)
    assert bool(out["vol_above_avg"].iloc[-1]) is True
    assert out["vol_above_avg"].iloc[:4].isna().all()


# ---------------------------------------------------------------- properties
@pytest.mark.parametrize("timeframe", ["daily", "weekly"])
def test_matches_independent_reference(cfg, timeframe):
    """Library output vs. the loop-based reference implementations on random-walk data."""
    params = indicator_params(cfg, timeframe)
    out = ind.compute_indicators(make_ohlcv(900, seed=7), params)
    report = val.validate_against_reference(out, params)
    assert report["pass"].all(), report.to_string()


@pytest.mark.parametrize("vw", [
    {"mode": "swing_high", "lookback": 30},
    {"mode": "period", "period": "W"},
    {"mode": "daily"},
])
def test_reference_agreement_for_other_vwap_modes(cfg, vw):
    params = {**indicator_params(cfg, "daily"), "vwap": vw}
    out = ind.compute_indicators(make_ohlcv(400, seed=3), params)
    report = val.validate_against_reference(out, params)
    assert report["pass"].all(), report.to_string()


def test_no_look_ahead(cfg):
    """Truncating the future must not change any indicator value on earlier bars."""
    params = indicator_params(cfg, "daily")
    df = make_ohlcv(500, seed=11)
    full = ind.compute_indicators(df, params)
    cut = ind.compute_indicators(df.iloc[:350], params)
    pd.testing.assert_frame_equal(full.iloc[:350], cut, check_freq=False, rtol=1e-9, atol=1e-9)


def test_compute_indicators_columns_and_warmup(cfg):
    params = indicator_params(cfg, "daily")
    out = ind.compute_indicators(make_ohlcv(400), params)
    expected = {"ema_20", "sma_50", "sma_200", "macd", "macd_signal", "macd_hist", "kdj_k", "kdj_d", "kdj_j",
                "bb_lower", "bb_mid", "bb_upper", "bb_width", "bb_pct", "vwap", "vwap_anchor", "vol_ma", "vol_ratio"}
    assert expected <= set(out.columns)
    assert out["sma_200"].first_valid_index() == out.index[199]
    assert out["sma_50"].first_valid_index() == out.index[49]
    assert out["macd_signal"].first_valid_index() == out.index[25 + 8]     # 26 bars for slow EMA + 9 for signal - 1
    assert len(out) == 400


def test_parameters_come_from_config_not_code(cfg):
    params = {**indicator_params(cfg, "daily"), "kdj": {"length": 14, "k_smooth": 3, "d_smooth": 3, "seed": 50},
              "ma": [{"kind": "sma", "length": 10}]}
    out = ind.compute_indicators(make_ohlcv(100), params)
    assert "sma_10" in out and "sma_50" not in out and out["kdj_k"].first_valid_index() == out.index[13]

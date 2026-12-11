"""The six indicators: MA, MACD, KDJ, Bollinger Bands, VWAP and volume vs its average.

MA, MACD and Bollinger come from pandas-ta; KDJ, VWAP and the volume ratio are coded here
(pandas-ta has no KDJ, and its VWAP cannot do swing anchors). Every parameter is passed in
from the config, so the same functions serve the daily and the weekly variant.

Input frame: index = DatetimeIndex, columns open, high, low, close, volume (see data.to_price_frame).
All indicators use only data up to and including each bar (no look-ahead).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pandas_ta as pta


# --------------------------------------------------------------------------- MA
def moving_average(close: pd.Series, kind: str, length: int) -> pd.Series:
    """EMA or SMA of ``close``. Warm-up bars are NaN (EMA is seeded with the first SMA)."""
    if kind == "ema":
        out = pta.ema(close, length=length)
    elif kind == "sma":
        out = pta.sma(close, length=length)
    else:
        raise ValueError("kind must be 'ema' or 'sma'")
    return out.rename(f"{kind}_{length}")


# --------------------------------------------------------------------------- MACD
def macd(close: pd.Series, fast: int, slow: int, signal: int) -> pd.DataFrame:
    """MACD line, signal line and histogram (macd - signal)."""
    raw = pta.macd(close, fast=fast, slow=slow, signal=signal)
    line = raw[[c for c in raw.columns if c.startswith("MACD_")][0]]
    hist = raw[[c for c in raw.columns if c.startswith("MACDh_")][0]]
    sig = raw[[c for c in raw.columns if c.startswith("MACDs_")][0]]
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": hist})


# --------------------------------------------------------------------------- Bollinger
def bollinger(close: pd.Series, length: int, std: float) -> pd.DataFrame:
    """Bollinger Bands on an SMA with population standard deviation (ddof=0, as TradingView).

    Also returns bb_width = (upper - lower) / mid and bb_pct = %B = (close - lower) / (upper - lower).
    """
    raw = pta.bbands(close, length=length, lower_std=std, upper_std=std, ddof=0, mamode="sma")
    pick = lambda prefix: raw[[c for c in raw.columns if c.startswith(prefix)][0]]  # noqa: E731
    lower, mid, upper = pick("BBL"), pick("BBM"), pick("BBU")
    band = (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "bb_lower": lower,
            "bb_mid": mid,
            "bb_upper": upper,
            "bb_width": (upper - lower) / mid,
            "bb_pct": (close - lower) / band,
        }
    )


# --------------------------------------------------------------------------- KDJ (by hand)
def kdj(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 9,
    k_smooth: int = 3,
    d_smooth: int = 3,
    seed: float = 50.0,
) -> pd.DataFrame:
    """KDJ from the stochastic RSV with recursive (SMA-style, alpha = 1/n) smoothing.

        RSV_t = 100 * (close - lowest low over `length`) / (highest high - lowest low)
        K_t   = (k_smooth - 1)/k_smooth * K_{t-1} + 1/k_smooth * RSV_t
        D_t   = (d_smooth - 1)/d_smooth * D_{t-1} + 1/d_smooth * K_t
        J_t   = 3 K_t - 2 D_t

    K and D start from ``seed`` (50) at the first bar with a valid RSV, the usual convention on
    Chinese-market platforms. The seed's influence fades within a few dozen bars, so values
    agree with other platforms once the series is a few hundred bars deep. If the window's
    high equals its low (flat), RSV is set to 50 (neutral).
    """
    hh = high.rolling(length).max()
    ll = low.rolling(length).min()
    span = (hh - ll).to_numpy()
    num = (close - ll).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsv = np.where(span > 0, 100.0 * num / span, 50.0)
    rsv = np.where(np.isnan(span) | np.isnan(num), np.nan, rsv)

    k = np.full(len(rsv), np.nan)
    d = np.full(len(rsv), np.nan)
    k_prev = d_prev = float(seed)
    for i, r in enumerate(rsv):
        if np.isnan(r):
            continue
        k_prev = (k_smooth - 1) / k_smooth * k_prev + r / k_smooth
        d_prev = (d_smooth - 1) / d_smooth * d_prev + k_prev / d_smooth
        k[i], d[i] = k_prev, d_prev
    out = pd.DataFrame({"rsv": rsv, "kdj_k": k, "kdj_d": d}, index=close.index)
    out["kdj_j"] = 3 * out["kdj_k"] - 2 * out["kdj_d"]
    return out


# --------------------------------------------------------------------------- VWAP (by hand)
def vwap(df: pd.DataFrame, mode: str = "swing_low", **kw: Any) -> pd.DataFrame:
    """Volume-weighted average price on bar data, using the typical price (H+L+C)/3.

    Modes (see config/default.yaml for the plain-English version):
      daily       typical price of each bar (a proxy; a real daily VWAP needs intraday data)
      period      cumulative VWAP resetting every ``period`` (pandas freq such as 'W', 'M', 'Q', 'Y')
      anchored    cumulative VWAP from the fixed date ``anchor``
      swing_low   anchored to the lowest low in the last ``lookback`` bars (re-anchors as bars arrive)
      swing_high  anchored to the highest high in the last ``lookback`` bars

    Returns a frame with ``vwap`` and, for the swing modes, ``vwap_anchor`` (the anchor date).
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0.0)
    pv = tp * vol

    if mode == "daily":
        return pd.DataFrame({"vwap": tp})

    if mode == "period":
        freq = kw.get("period", "M")
        key = df.index.to_period(freq)
        cum_pv = pv.groupby(key).cumsum()
        cum_v = vol.groupby(key).cumsum()
        return pd.DataFrame({"vwap": cum_pv / cum_v.replace(0, np.nan)})

    if mode == "anchored":
        anchor = pd.Timestamp(kw["anchor"])
        mask = df.index >= anchor
        cum_pv = pv.where(mask, 0.0).cumsum()
        cum_v = vol.where(mask, 0.0).cumsum()
        out = cum_pv / cum_v.replace(0, np.nan)
        return pd.DataFrame({"vwap": out.where(mask)})

    if mode in ("swing_low", "swing_high"):
        lookback = int(kw["lookback"])
        n = len(df)
        cpv = np.concatenate([[0.0], np.cumsum(pv.to_numpy())])  # cpv[i] = sum of first i bars
        cv = np.concatenate([[0.0], np.cumsum(vol.to_numpy())])
        extreme = (df["low"] if mode == "swing_low" else df["high"]).to_numpy()
        out = np.full(n, np.nan)
        anchors = np.full(n, -1, dtype=int)
        for t in range(lookback - 1, n):
            window = extreme[t - lookback + 1 : t + 1]
            if np.isnan(window).any():
                continue
            # most recent bar that holds the extreme (ties -> latest anchor)
            if mode == "swing_low":
                a = t - lookback + 1 + (lookback - 1 - int(np.argmin(window[::-1])))
            else:
                a = t - lookback + 1 + (lookback - 1 - int(np.argmax(window[::-1])))
            vol_sum = cv[t + 1] - cv[a]
            if vol_sum > 0:
                out[t] = (cpv[t + 1] - cpv[a]) / vol_sum
                anchors[t] = a
        anchor_dates = pd.Series(
            [df.index[a] if a >= 0 else pd.NaT for a in anchors], index=df.index, dtype="datetime64[ns]"
        )
        return pd.DataFrame({"vwap": out, "vwap_anchor": anchor_dates}, index=df.index)

    raise ValueError(f"Unknown VWAP mode: {mode}")


# --------------------------------------------------------------------------- volume
def volume_vs_average(volume: pd.Series, length: int) -> pd.DataFrame:
    """Volume, its simple moving average (current bar included, as TradingView), ratio and flag."""
    avg = volume.rolling(length).mean()
    ratio = volume / avg.replace(0, np.nan)
    return pd.DataFrame({"vol_ma": avg, "vol_ratio": ratio, "vol_above_avg": (volume > avg).where(avg.notna())})


# --------------------------------------------------------------------------- all together
def compute_indicators(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Return ``df`` with every indicator column appended.

    ``params`` is one timeframe block of the config (``cfg['indicators']['daily']`` or ``['weekly']``).
    """
    parts = [df]
    parts.append(pd.concat([moving_average(df["close"], m["kind"], int(m["length"])) for m in params["ma"]], axis=1))
    parts.append(macd(df["close"], int(params["macd"]["fast"]), int(params["macd"]["slow"]), int(params["macd"]["signal"])))
    k = params["kdj"]
    parts.append(
        kdj(df["high"], df["low"], df["close"], int(k["length"]), int(k["k_smooth"]), int(k["d_smooth"]), float(k.get("seed", 50)))
    )
    b = params["bollinger"]
    parts.append(bollinger(df["close"], int(b["length"]), float(b["std"])))
    v = dict(params["vwap"])
    parts.append(vwap(df, v.pop("mode"), **v))
    parts.append(volume_vs_average(df["volume"], int(params["volume"]["length"])))
    return pd.concat(parts, axis=1)

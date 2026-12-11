"""Independent reference implementations and comparison helpers.

The reference functions use plain Python lists and loops (no pandas rolling/ewm, no pandas-ta),
written straight from the textbook definitions. They exist only to cross-check ``indicators.py``.
Agreement here shows the pandas/pandas-ta code is wired correctly; it does NOT replace the manual
check against TradingView described in docs/VALIDATION.md (different platforms differ in seeding
and price basis, which only a side-by-side look can confirm).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

NAN = float("nan")


def ref_sma(x: Sequence[float], n: int) -> list[float]:
    return [NAN if i < n - 1 else sum(x[i - n + 1 : i + 1]) / n for i in range(len(x))]


def ref_ema(x: Sequence[float], n: int) -> list[float]:
    """EMA with alpha = 2/(n+1), seeded with the SMA of the first n values (TradingView's ta.ema).

    Leading NaNs in ``x`` are skipped: the seed uses the first n non-NaN values.
    """
    out = [NAN] * len(x)
    first = next((i for i, v in enumerate(x) if not math.isnan(v)), None)
    if first is None or len(x) - first < n:
        return out
    alpha = 2.0 / (n + 1)
    seed_at = first + n - 1
    prev = sum(x[first : seed_at + 1]) / n
    out[seed_at] = prev
    for i in range(seed_at + 1, len(x)):
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def ref_macd(x: Sequence[float], fast: int, slow: int, signal: int) -> tuple[list[float], list[float], list[float]]:
    f, s = ref_ema(x, fast), ref_ema(x, slow)
    line = [a - b if not (math.isnan(a) or math.isnan(b)) else NAN for a, b in zip(f, s)]
    sig = ref_ema(line, signal)
    hist = [a - b if not (math.isnan(a) or math.isnan(b)) else NAN for a, b in zip(line, sig)]
    return line, sig, hist


def ref_bollinger(x: Sequence[float], n: int, k: float) -> tuple[list[float], list[float], list[float]]:
    lo, mid, up = [], [], []
    for i in range(len(x)):
        if i < n - 1:
            lo.append(NAN); mid.append(NAN); up.append(NAN)
            continue
        w = x[i - n + 1 : i + 1]
        m = sum(w) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in w) / n)  # population sd
        lo.append(m - k * sd); mid.append(m); up.append(m + k * sd)
    return lo, mid, up


def ref_kdj(h, l, c, n: int = 9, ks: int = 3, ds: int = 3, seed: float = 50.0):
    K, D, J = [], [], []
    k_prev = d_prev = seed
    for i in range(len(c)):
        if i < n - 1:
            K.append(NAN); D.append(NAN); J.append(NAN)
            continue
        hh, ll = max(h[i - n + 1 : i + 1]), min(l[i - n + 1 : i + 1])
        rsv = 100.0 * (c[i] - ll) / (hh - ll) if hh > ll else 50.0
        k_prev = (ks - 1) / ks * k_prev + rsv / ks
        d_prev = (ds - 1) / ds * d_prev + k_prev / ds
        K.append(k_prev); D.append(d_prev); J.append(3 * k_prev - 2 * d_prev)
    return K, D, J


def ref_vwap_swing(h, l, c, v, lookback: int, kind: str = "low") -> list[float]:
    out = [NAN] * len(c)
    ext = l if kind == "low" else h
    for t in range(lookback - 1, len(c)):
        window = ext[t - lookback + 1 : t + 1]
        target = min(window) if kind == "low" else max(window)
        a = max(i for i in range(t - lookback + 1, t + 1) if ext[i] == target)  # latest tie
        num = sum((h[i] + l[i] + c[i]) / 3.0 * v[i] for i in range(a, t + 1))
        den = sum(v[i] for i in range(a, t + 1))
        out[t] = num / den if den > 0 else NAN
    return out


def ref_vwap_period(h, l, c, v, keys: Sequence) -> list[float]:
    out, num, den, last = [], 0.0, 0.0, object()
    for i in range(len(c)):
        if keys[i] != last:
            num, den, last = 0.0, 0.0, keys[i]
        num += (h[i] + l[i] + c[i]) / 3.0 * v[i]
        den += v[i]
        out.append(num / den if den > 0 else NAN)
    return out


def ref_volume_avg(v: Sequence[float], n: int) -> list[float]:
    return ref_sma(v, n)


# --------------------------------------------------------------------------- comparison
def compare_series(name: str, got: pd.Series, expected: Sequence[float], abs_tol: float = 1e-8, rel_tol: float = 1e-8) -> dict:
    """Compare a computed series to reference values; NaN positions must agree exactly."""
    exp = np.asarray(expected, dtype=float)
    g = got.to_numpy(dtype=float)
    nan_mismatch = int((np.isnan(g) != np.isnan(exp)).sum())
    both = ~np.isnan(g) & ~np.isnan(exp)
    diff = np.abs(g[both] - exp[both])
    tol = abs_tol + rel_tol * np.abs(exp[both])
    return {
        "indicator": name,
        "compared_bars": int(both.sum()),
        "nan_mismatches": nan_mismatch,
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "n_outside_tol": int((diff > tol).sum()),
        "pass": bool(nan_mismatch == 0 and (diff <= tol).all()),
    }


def validate_against_reference(ind: pd.DataFrame, params: dict, abs_tol: float = 1e-8, rel_tol: float = 1e-8) -> pd.DataFrame:
    """Recompute every indicator with the reference code and compare to the columns in ``ind``.

    ``ind`` is the output of ``indicators.compute_indicators`` (it still carries open/high/low/close/volume).
    """
    h, l, c, v = (ind[k].tolist() for k in ("high", "low", "close", "volume"))
    rows = []
    cmp = lambda name, col, exp: rows.append(compare_series(name, ind[col], exp, abs_tol, rel_tol))  # noqa: E731

    for m in params["ma"]:
        ref = (ref_ema if m["kind"] == "ema" else ref_sma)(c, int(m["length"]))
        cmp(f"{m['kind']}_{m['length']}", f"{m['kind']}_{m['length']}", ref)
    line, sig, hist = ref_macd(c, int(params["macd"]["fast"]), int(params["macd"]["slow"]), int(params["macd"]["signal"]))
    cmp("macd", "macd", line); cmp("macd_signal", "macd_signal", sig); cmp("macd_hist", "macd_hist", hist)
    k = params["kdj"]
    K, D, J = ref_kdj(h, l, c, int(k["length"]), int(k["k_smooth"]), int(k["d_smooth"]), float(k.get("seed", 50)))
    cmp("kdj_k", "kdj_k", K); cmp("kdj_d", "kdj_d", D); cmp("kdj_j", "kdj_j", J)
    b = params["bollinger"]
    lo, mid, up = ref_bollinger(c, int(b["length"]), float(b["std"]))
    cmp("bb_lower", "bb_lower", lo); cmp("bb_mid", "bb_mid", mid); cmp("bb_upper", "bb_upper", up)
    vw = params["vwap"]
    if vw["mode"] in ("swing_low", "swing_high"):
        cmp(f"vwap ({vw['mode']})", "vwap", ref_vwap_swing(h, l, c, v, int(vw["lookback"]), vw["mode"].split("_")[1]))
    elif vw["mode"] == "period":
        keys = ind.index.to_period(vw.get("period", "M")).astype(str).tolist()
        cmp("vwap (period)", "vwap", ref_vwap_period(h, l, c, v, keys))
    elif vw["mode"] == "daily":
        cmp("vwap (daily)", "vwap", [(a + b_ + d) / 3 for a, b_, d in zip(h, l, c)])
    n = int(params["volume"]["length"])
    cmp("vol_ma", "vol_ma", ref_volume_avg(v, n))
    return pd.DataFrame(rows)

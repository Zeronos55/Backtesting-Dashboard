import numpy as np
import pandas as pd

from btdash import validation as val


def test_compare_series_detects_differences_and_nan_mismatch():
    got = pd.Series([np.nan, 1.0, 2.0, 3.0])
    ok = val.compare_series("x", got, [np.nan, 1.0, 2.0, 3.0])
    assert ok["pass"] and ok["compared_bars"] == 3 and ok["max_abs_diff"] == 0
    off = val.compare_series("x", got, [np.nan, 1.0, 2.0, 3.1])
    assert not off["pass"] and off["n_outside_tol"] == 1
    nan_bad = val.compare_series("x", got, [1.0, 1.0, 2.0, 3.0])
    assert not nan_bad["pass"] and nan_bad["nan_mismatches"] == 1


def test_reference_functions_hand_values():
    assert val.ref_sma([1, 2, 3, 4], 2)[1:] == [1.5, 2.5, 3.5]
    assert val.ref_ema([1, 2, 3, 4, 5], 3)[2:] == [2.0, 3.0, 4.0]
    lo, mid, up = val.ref_bollinger([2, 4, 4, 4, 5, 5, 7, 9], 8, 2)
    assert (lo[-1], mid[-1], up[-1]) == (1.0, 5.0, 9.0)

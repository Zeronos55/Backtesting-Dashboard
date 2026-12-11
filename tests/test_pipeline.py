import pandas as pd

from btdash import pipeline
from conftest import make_raw


def test_build_indicator_frame_daily_and_weekly(cfg):
    raw = make_raw(1200)
    d = pipeline.build_indicator_frame(cfg, raw, "daily")
    w = pipeline.build_indicator_frame(cfg, raw, "weekly")
    assert len(d) == 1200 and len(w) < 300
    assert "ema_20" in d and "ema_20" not in w and "sma_200" in w
    assert w.index.dayofweek.max() <= 4
    # adjusted basis uses adj_close; split_only uses close
    assert d["close"].iloc[-1] == raw["adj_close"].iloc[-1]
    s = pipeline.build_indicator_frame(cfg, raw, "daily", basis="split_only")
    assert s["close"].iloc[-1] == raw["close"].iloc[-1]


def test_validate_script_end_to_end(cfg, tmp_path, monkeypatch):
    import importlib.util, sys
    from btdash import data
    raw = make_raw(800)
    cfg_cache = tmp_path / "cache"
    data.write_cache(raw, "AAPL", cfg["data"]["start"], cfg["data"]["end"], cfg_cache, "parquet")
    import yaml
    c = {**cfg, "data": {**cfg["data"], "cache_dir": str(cfg_cache)}}
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(c))
    spec = importlib.util.spec_from_file_location("validate_script", "scripts/validate_indicators.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--out-dir", str(tmp_path / "out")])
    assert mod.main() == 0
    sheet = pd.read_csv(tmp_path / "out" / "AAPL_daily_tradingview_check.csv", index_col=0)
    assert len(sheet) == cfg["validation"]["export_rows"] and "kdj_j" in sheet

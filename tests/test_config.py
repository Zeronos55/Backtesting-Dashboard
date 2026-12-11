import copy

import pytest

from btdash.config import indicator_params, load_config, validate_config


def test_default_config_loads_and_resolves_cache_dir(cfg):
    assert cfg["data"]["benchmark"] == "SPY"
    assert 10 <= len(cfg["data"]["tickers"]) <= 20
    assert cfg["data"]["cache_dir"].startswith("/")


def test_planning_doc_defaults(cfg):
    d, w = indicator_params(cfg, "daily"), indicator_params(cfg, "weekly")
    assert {(m["kind"], m["length"]) for m in d["ma"]} >= {("ema", 20), ("sma", 50)}
    assert d["macd"] == {"fast": 12, "slow": 26, "signal": 9}
    assert (d["kdj"]["length"], d["kdj"]["k_smooth"], d["kdj"]["d_smooth"]) == (9, 3, 3)
    assert (w["kdj"]["length"], w["kdj"]["k_smooth"], w["kdj"]["d_smooth"]) == (14, 3, 3)
    assert {(m["kind"], m["length"]) for m in w["ma"]} == {("sma", 50), ("sma", 200)}
    assert d["bollinger"] == {"length": 20, "std": 2.0}
    assert d["volume"]["length"] == 20


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["data"].update(tickers=[]),
        lambda c: c["data"].update(cache_format="xlsx"),
        lambda c: c["data"].update(start="2030-01-01"),
        lambda c: c["indicators"]["daily"]["macd"].update(fast=30),
        lambda c: c["indicators"]["daily"]["vwap"].update(mode="nope"),
        lambda c: c.pop("checks"),
    ],
)
def test_bad_configs_are_rejected(cfg, mutate):
    bad = copy.deepcopy(cfg)
    mutate(bad)
    with pytest.raises(ValueError):
        validate_config(bad)


def test_unknown_timeframe(cfg):
    with pytest.raises(ValueError):
        indicator_params(cfg, "monthly")


def test_load_config_from_path(tmp_path):
    src = (load_config.__globals__["DEFAULT_CONFIG_PATH"]).read_text()
    p = tmp_path / "c.yaml"
    p.write_text(src)
    assert load_config(p)["data"]["start"] == "2012-01-01"

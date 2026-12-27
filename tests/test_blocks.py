"""The 95% range of the mean trade when trades depend on each other, and the profit of the same trade at any time."""
import math

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import blocks
from market_theory_engine.tradeable import _bootstrap_verdict


def overlapping(g, days=300, markets=20, hold=10):
    """Trades without profit in markets that move together, open for ``hold`` days."""
    r = math.sqrt(0.3) * g.standard_normal((days, 1)) + math.sqrt(0.7) * g.standard_normal((days, markets))
    c = np.vstack([np.zeros((1, markets)), np.cumsum(r, 0)])
    starts = [np.arange(g.integers(hold), days - hold, hold) for _ in range(markets)]
    t, m = np.concatenate(starts), np.repeat(np.arange(markets), [a.size for a in starts])
    return c[t + hold, m] - c[t, m], t, hold


def test_dependent_trades_without_profit_are_rarely_tradeable():
    g, W = np.random.default_rng(5), 300
    old = new = 0
    for k in range(W):
        x, day, hold = overlapping(g)
        lo, _, L = blocks.block_range(x, day, hold, 400, k)
        assert L == 20
        new += lo > 0
        old += np.percentile(x[g.integers(0, x.size, (400, x.size))].mean(1), 2.5) > 0
    assert new / W <= 0.06 < 0.10 <= old / W


def test_independent_trades_keep_about_the_same_range():
    x = np.random.default_rng(1).standard_normal(500) + 0.1
    lo, hi, L = blocks.block_range(x, np.arange(500))
    se = x.std(ddof=1) / math.sqrt(500)
    assert L == 1 and 0.85 < (hi - lo) / (2 * 1.96 * se) < 1.2 and lo < x.mean() < hi


def test_the_block_length_follows_the_holding_time():
    assert [blocks.block_days(300, h) for h in (1, 2, 5, 10)] == [1, 5, 10, 20]
    assert blocks.block_days(20, 10) == 4 and blocks.block_days(3, 5) == 1


def test_a_trade_over_midnight_is_not_a_long_trade():
    """Hourly bars, buy at 22:00 or 23:00 UTC for 3 hours: three bars, less than a day, so blocks of one day."""
    ts = pd.date_range("2024-01-01", periods=24 * 120, freq="h", tz="UTC")
    r = np.random.default_rng(4).normal(0, 20, ts.size)
    item = {"family": "CLOCK-LOC", "actor": ["DAILY_22:00", "PRICE+", 3], "sign": 1.0}
    from market_theory_engine.tradeable import _score_item

    rec = _score_item(item, ts, ts.size, ts.size // 2, r, None, 1.0)
    assert rec["computable"] and rec["block_days"] == 1 and rec["n_firings"] > 50


def test_too_few_trades_give_no_range():
    for how in blocks.METHODS:
        r = _bootstrap_verdict([80.0], 5.0, interval=how)
        assert r["interval_bp"] == [None, None] and r["verdict"] == "UNDETERMINED" and r["net_bp"] == 75.0
    same_day = _bootstrap_verdict([80.0, 81.0, 79.0], 5.0, day=[4, 4, 4])
    assert same_day["interval_bp"] == [None, None] and same_day["verdict"] == "UNDETERMINED"


def test_the_old_range_is_still_there():
    x = np.random.default_rng(2).standard_normal(60) * 10 + 3
    r = _bootstrap_verdict(x, 1.0, interval="independent")
    rng = np.random.default_rng(20261220)
    b = np.concatenate([x[rng.integers(0, 60, (1000, 60))].mean(1) for _ in range(10)])
    assert r["gross_interval_bp"] == pytest.approx(np.percentile(b, [2.5, 97.5]))
    assert r["interval_bp"] == pytest.approx(np.percentile(b - 1.0, [2.5, 97.5]))
    with pytest.raises(ValueError, match="independent"):
        _bootstrap_verdict(x, 1.0, interval="days")


def test_check_shows_the_same_trade_at_any_time():
    ts = pd.bdate_range("2018-01-01", periods=1500, tz="UTC")
    g = np.random.default_rng(3)
    r = g.normal(8, 60, ts.size) + np.where(ts.dayofweek == 0, 70.0, 0.0)                  # a rising market with a strong Monday
    df = pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r) / 1e4)})
    res = mte.scan(df, days=1500)
    hit = [a for a in res["accepted"] if (a.get("economics") or {}).get("confirm")]
    assert hit
    e = hit[0]["economics"]["confirm"]
    cut = pd.Timestamp(res["search_end"])
    assert e["bp_any_time"] == pytest.approx(hit[0]["sign"] * r[ts >= cut].mean() * hit[0]["program"]["w_post"], abs=1.5)
    assert e["bp_per_trade"] > e["bp_any_time"] > 0

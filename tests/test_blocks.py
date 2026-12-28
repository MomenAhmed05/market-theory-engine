"""The 95% range of the mean trade when trades depend on each other, and the profit of the same trade at any time."""
import math

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import blocks
from market_theory_engine.tradeable import _bootstrap_verdict, _score_item


def overlapping(g, days=300, markets=20, hold=10):
    """Trades without profit in markets that move together, open for ``hold`` days: parts for each day, and the whole trades."""
    r = math.sqrt(0.3) * g.standard_normal((days, 1)) + math.sqrt(0.7) * g.standard_normal((days, markets))
    path = np.vstack([np.zeros((1, markets)), np.cumsum(r, 0)])
    starts = [np.arange(g.integers(hold), days - hold, hold) for _ in range(markets)]
    t, m = np.concatenate(starts), np.repeat(np.arange(markets), [a.size for a in starts])
    parts = blocks.split_days(t, t + hold, m, np.ones(t.size), path, np.arange(days + 1), 1)
    return parts, path[t + hold, m] - path[t, m]


def test_dependent_trades_without_profit_are_rarely_tradeable():
    g, W = np.random.default_rng(5), 300
    old = new = 0
    for k in range(W):
        parts, x = overlapping(g)
        new += blocks.trade_range(*parts, 0.0, 400, k)["net"][0] > 0
        old += np.percentile(x[g.integers(0, x.size, (400, x.size))].mean(1), 2.5) > 0
    assert new / W <= 0.06 < 0.10 <= old / W


def test_parts_add_up_to_the_trades():
    parts, x = overlapping(np.random.default_rng(6))
    _, trade, profit, share = parts
    assert np.bincount(trade, profit) == pytest.approx(x) and np.bincount(trade, share) == pytest.approx(np.ones(x.size))
    r = blocks.trade_range(*parts, 0.5)
    assert r["net"] == pytest.approx([v - 0.5 for v in r["gross"]])                       # one cost for all trades moves the range
    each = blocks.trade_range(*parts, np.full(x.size, 0.5))
    assert each["net"] == pytest.approx(r["net"]) and each["gross"] == pytest.approx(r["gross"])


def test_a_weekend_without_prices_carries_no_share():
    has_price = np.repeat([1, 1, 0, 0, 1], 24)                                            # hourly bars, days 2 and 3 are empty
    r = np.where(has_price, 1.0, 0.0)
    path, live = np.r_[0.0, np.cumsum(r)][:, None], np.r_[0, np.cumsum(has_price)]
    day, _, profit, share = blocks.split_days([36], [108], np.array([0]), np.ones(1), path, live, 24)
    assert dict(zip(day.tolist(), share.tolist())) == {1: 0.5, 2: 0.0, 3: 0.0, 4: 0.5} and profit.sum() == 24
    r = blocks.trade_range(np.r_[day, 0], np.r_[np.zeros(4, int), 1], np.r_[profit, 5.0], np.r_[share, 1.0], 0.0, live=has_price[::24] > 0)
    assert r["block_days"] == 1.0 and r["net"][0] is not None


def test_independent_trades_keep_about_the_same_range():
    x = np.random.default_rng(1).standard_normal(500) + 0.1
    lo, hi, L = blocks.daily_range(x, np.ones(500))
    se = x.std(ddof=1) / math.sqrt(500)
    assert L == pytest.approx(500 ** (1 / 3) / 2) and 0.85 < (hi[0] - lo[0]) / (2 * 1.96 * se) < 1.2 and lo[0] < x.mean() < hi[0]


def test_the_block_grows_without_a_jump():
    L = np.array([blocks.block_days(n) for n in range(1, 3000)])
    assert L[0] == 1 and (np.diff(L) >= 0).all() and np.diff(L).max() < 0.06


def test_a_trade_over_midnight_counts_on_both_days():
    """Hourly bars, buy at 22:00 or 23:00 UTC for 3 hours. The range uses the profit of each day."""
    ts = pd.date_range("2024-01-01", periods=24 * 120, freq="h", tz="UTC")
    r = np.random.default_rng(4).normal(0, 20, ts.size)
    item = {"family": "CLOCK-LOC", "actor": ["DAILY_22:00", "PRICE+", 3], "sign": 1.0}
    rec = _score_item(item, ts, ts.size, ts.size // 2, r, None, 1.0)
    first = np.flatnonzero((ts.hour == 22) & (np.arange(ts.size) >= ts.size // 2)) + rec["align_offset"]
    first = first[first + 3 <= ts.size]
    day, bars = np.arange(ts.size) // 24, (first[:, None] + np.arange(3)).ravel()
    lo, hi, _ = blocks.daily_range(np.bincount(day[bars] - day[first[0]], r[bars]), np.bincount(day[bars] - day[first[0]]) / 3)
    assert rec["n_firings"] == first.size and rec["gross_interval_bp"] == pytest.approx([lo[0], hi[0]])


def test_too_few_trades_give_no_range():
    for how in blocks.METHODS:
        r = _bootstrap_verdict([80.0], 5.0, interval=how)
        assert r["interval_bp"] == [None, None] and r["verdict"] == "UNDETERMINED" and r["net_bp"] == 75.0
    long = np.full(20, 4.0) + np.random.default_rng(0).normal(0, 1, 20)                   # one trade, open for 20 days
    one = _bootstrap_verdict([long.sum()], 5.0, parts=(np.arange(20), np.zeros(20, int), long, np.full(20, 0.05)))
    assert one["interval_bp"] == [None, None] and one["verdict"] == "UNDETERMINED"
    x = np.array([80.0, 81.0, 79.0])
    same_day = _bootstrap_verdict(x, 5.0, parts=(np.full(3, 4), np.arange(3), x, np.ones(3)))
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


@pytest.mark.parametrize("fill", ["close", "open"])
def test_the_range_uses_the_same_profit_as_the_report(monkeypatch, fill):
    ts = pd.bdate_range("2016-01-01", periods=1500, tz="UTC")
    g = np.random.default_rng(8)
    r = g.normal(0, 60, ts.size) + np.where(ts.dayofweek == 0, 80.0, 0.0)
    close = 100 * np.exp(np.cumsum(r) / 1e4)
    df = pd.DataFrame({"ts": ts, "open": np.r_[100.0, close[:-1]] * np.exp(g.normal(0, 5, ts.size) / 1e4), "close": close})
    res = mte.scan(df.iloc[:1200], days=None)
    seen, real = [], blocks.trade_range
    monkeypatch.setattr(blocks, "trade_range", lambda *a, **k: seen.append(a) or real(*a, **k))
    cost = np.where(ts.dayofweek == 0, 12.0, 3.0)
    out = [t for t in mte.tradeable(df, res, cost_bp=cost, days=3000, fill=fill, holdout_from=ts[1201]) if t.get("n_firings")]
    assert out and len(seen) == len(out)
    for t, (_, trade, profit, share, paid, *_rest) in zip(out, seen):
        n = t["n_firings"]
        assert np.bincount(trade, share) == pytest.approx(np.ones(n))
        assert profit.sum() / n == pytest.approx(t["gross_bp"]) and (profit.sum() - np.sum(paid)) / n == pytest.approx(t["net_bp"])
        assert t["interval_bp"][0] < t["net_bp"] < t["interval_bp"][1]

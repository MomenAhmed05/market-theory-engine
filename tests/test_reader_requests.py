"""Three requests of readers: splits are not crashes, the file is counted before the results, and the search says what it can miss."""

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import check, power
from market_theory_engine.view import coverage


def _stock(n=700, seed=1, sd=0.012):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.standard_t(6, n) * sd * 0.8))
    o = np.r_[c[0], c[:-1]] * np.exp(g.normal(0, 0.003, n))
    h, w = np.maximum(o, c) * np.exp(np.abs(g.normal(0, 0.004, n))), np.minimum(o, c) * np.exp(-np.abs(g.normal(0, 0.004, n)))
    return pd.DataFrame({"ts": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": h, "low": w, "close": c, "volume": g.lognormal(13, 0.25, n)})


def _split(d, i, q):
    d = d.copy()
    d.loc[: i - 1, ["open", "high", "low", "close"]] *= q
    d.loc[: i - 1, "volume"] /= q
    return d


@pytest.mark.parametrize("q", [7.0, 2.0, 1.5, 0.1])
def test_a_split_gives_the_same_returns_and_forecast_as_adjusted_prices(q):
    d = _stock()
    raw = _split(d, 650, q)
    a, (b, meta) = mte.prepare(d, days=None)[0], mte.prepare(raw, days=None)
    np.testing.assert_allclose(a["ret"], b["ret"], atol=1e-12)
    assert np.allclose(b["close"], raw["close"]) and "split of" in " ".join(meta["notes"])
    if q == 7.0:
        x, y = mte.forecast(d, days=None), mte.forecast(raw, days=None)
        np.testing.assert_allclose(x["var_bp2"], y["var_bp2"], rtol=1e-6)


def test_a_crash_that_halves_the_price_is_kept():
    d = _stock()
    fall = d.copy()
    fall.loc[650:, ["open", "high", "low", "close"]] *= 0.5
    fall.loc[650, "volume"] *= 9                                       # many shares change hands
    r = mte.prepare(fall, days=None)[0]["ret"]
    assert r[650] < -0.45
    wide = d.copy()
    wide.loc[650:, ["open", "high", "low", "close"]] *= 0.5
    wide.loc[650, "high"] *= 1.3                                       # or the bar is wide
    assert mte.prepare(wide, days=None)[0]["ret"][650] < -0.45


def test_doubtful_splits_are_kept_and_the_user_decides():
    raw = _split(_stock(), 650, 2.0)[["ts", "close"]]                  # nothing but prices: it could be a crash
    f, meta = mte.prepare(raw, days=None)
    assert f["ret"][650] < -0.45 and "maybe a split. It is kept" in " ".join(meta["notes"])
    f, meta = mte.prepare(raw, days=None, splits="drop")
    assert abs(f["ret"][650]) < 0.1 and "taken out" in " ".join(meta["notes"])
    full = _split(_stock(), 650, 2.0)
    assert mte.prepare(full, days=None, splits="keep")[0]["ret"][650] < -0.45
    with pytest.raises(ValueError, match="auto, drop or keep"):
        mte.prepare(full, splits="no")


def test_a_split_decision_never_needs_later_bars():
    raw = _split(_stock(), 650, 3.0)
    a, b = mte.prepare(raw.iloc[:651], days=None)[0], mte.prepare(raw, days=None)[0]
    np.testing.assert_array_equal(a["ret"], b["ret"][:651])


def test_own_returns_are_used_as_they_are():
    raw = _split(_stock(), 650, 7.0)
    raw["ret"] = raw["close"].pct_change()
    f, meta = mte.prepare(raw, days=None)
    assert f["ret"][650] < -0.8 and "its own returns" in " ".join(meta["notes"])


def _bars(days=70, seed=0):
    n = 288 * days
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 7e-4, n)))
    return pd.DataFrame({"ts": pd.date_range("2025-01-01", periods=n, freq="5min"), "close": c})


def test_coverage_counts_what_is_not_there():
    d = _bars()
    assert "no gaps" in coverage(mte.prepare(d)[1]["coverage"])
    lost = d["ts"].dt.strftime("%Y-%m-%d").isin(["2025-01-20", "2025-02-11"]) | d.index.isin(range(5000, 5010))
    e = d[~lost].copy()
    e.iloc[300:307, 1] = np.nan
    e = pd.concat([e, e.iloc[1000:1040]])
    c = mte.prepare(e)[1]["coverage"]
    assert c == {"rows_read": len(e), "repeated_times": 40, "without_price": 7, "bars": len(d) - 2 * 288 - 10 - 7,
                 "empty_days": 2, "missing_bars": 17}


def test_nights_weekends_and_summer_time_are_not_gaps():
    ny = pd.date_range("2024-01-02 09:30", "2024-12-31 16:00", freq="5min", tz="America/New_York")
    m = ny.hour * 60 + ny.minute
    ny = ny[(ny.dayofweek < 5) & (m >= 570) & (m < 960)]
    d = pd.DataFrame({"ts": ny.tz_convert("UTC"), "close": 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 1e-3, ny.size)))})
    c = mte.prepare(d)[1]["coverage"]
    assert c["empty_days"] == 0 and c["missing_bars"] == 0
    c = mte.prepare(d[d["ts"].dt.strftime("%m-%d") != "07-04"])[1]["coverage"]
    assert c["empty_days"] == 1 and c["missing_bars"] == 0
    c = mte.prepare(_stock().drop(index=[100, 200]), days=None)[1]["coverage"]
    assert c["empty_days"] == 2


def test_limit_does_not_depend_on_the_cores_and_big_patterns_are_found():
    f = mte.prepare(_stock(600)[["ts", "close"]], days=None)[0]
    assert power.detection_limit(f, runs=6) == power.detection_limit(f, runs=6, n_jobs=2)
    a = power.detection_limit(f, runs=12, n_jobs=2)
    k = a["kinds"][0]
    assert k["reached"] and k["low"] <= k["bp"] <= k["high"]
    z = mte.scan(f)["smallest_visible"]["one_weekday_bp"]               # the number for daily bars, measured on 1,440 made-up markets
    assert 0.5 < k["bp"] / z < 2.0
    assert power.days_needed(20, 10, 90) == 360 and power.days_needed(5, 10, 90) is None


def test_planted_copy_keeps_the_market_and_removes_old_patterns():
    d = _bars(200)
    r = np.diff(np.log(d["close"]), prepend=np.log(d["close"][0])) + 1e-3 * (np.arange(len(d)) % 288 == 100)
    f = mte.prepare(d.assign(close=100 * np.exp(np.cumsum(r))), days=None)[0]
    g = power._copy(f, np.random.default_rng(0), np.array([], dtype=int), 0.0, 3)
    at = np.arange(len(d)) % 288 == 100
    assert f["ret"][at].mean() > 8e-4 and abs(g["ret"][at].mean()) < 3e-4
    np.testing.assert_allclose(np.abs(np.log1p(g["ret"][1:])), np.abs(np.log1p(f["ret"][1:])), atol=1e-12)


def test_check_prints_coverage_before_the_patterns_and_names_the_limit(tmp_path):
    p = tmp_path / "five.csv"
    _bars().to_csv(p, index=False)
    t = check.check(str(p), out=str(tmp_path / "o"), card=False)["summary"]
    assert t.index("coverage") < t.index("PATTERNS") and "--power" in t


def test_limit_text_uses_the_real_length_of_the_file():
    from market_theory_engine.view import limits

    k = {"pattern": "one time, every day", "bp": 20.0, "low": 18.0, "high": 23.0, "days": 90, "reached": True}
    rare = {"pattern": "one time, one weekday", "bp": 300.0, "low": 1.0, "high": 1.0, "days": 13, "reached": False}
    res = {"world_meta": {"days": 730}, "detection_limit": {"days": 90, "hold_minutes": 15, "kinds": [k, rare]}}
    a, b = limits(res, 10)
    assert "about 360 days" in a and "not found at any size, 13 such days" in b
    assert "days of data" not in limits(res, 30)[0]


def test_the_price_of_this_moment_in_the_last_row_is_left_out():
    d = _bars().iloc[::12].reset_index(drop=True)
    live = pd.concat([d, pd.DataFrame({"ts": [d["ts"].iloc[-1] + pd.Timedelta(minutes=2, seconds=44)], "close": [100.0]})], ignore_index=True)
    f, meta = mte.prepare(live)
    assert len(f) == len(d) and "not a finished bar" in " ".join(meta["notes"])


def _reverse(d, i, q, wild=0.0):
    """The same market with q old shares for 1 new one before row i; ``wild`` adds large moves before it."""
    out = d.copy()
    g = np.random.default_rng(3)
    z = np.exp(np.where(np.arange(len(d)) < i - 1, wild * g.choice([-1.0, 1.0], len(d)), 0.0))
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * z
        out.loc[: i - 1, c] /= q
    out.loc[: i - 1, "volume"] *= q
    return out


@pytest.mark.parametrize("q", [4.0, 10.0, 30.0])
@pytest.mark.parametrize("wild", [0.0, 0.2])
def test_a_reverse_split_is_not_a_rise_also_in_a_wild_stock(q, wild):
    f, meta = mte.prepare(_reverse(_stock(), 650, q, wild), days=None)
    assert abs(f["ret"][650]) < 0.45 and "reverse split of about" in " ".join(meta["notes"])
    assert [round(x[1]) for x in meta["splits"]] == [round(q)]


@pytest.mark.parametrize("shares", [1.05, 3.0, 40.0])
def test_a_real_rise_with_more_traded_shares_stays(shares):
    d = _stock()
    for c in ("open", "high", "low", "close"):
        d.loc[650:, c] *= 5.0
    d.loc[650, "volume"] = shares * d["volume"][645:650].median()
    f, meta = mte.prepare(d, days=None)
    assert f["ret"][650] > 3.0 and not meta.get("splits")


def test_a_reverse_split_decision_never_needs_later_bars():
    raw = _reverse(_stock(), 650, 10.0, 0.2)
    a, b = mte.prepare(raw, days=None)[0], mte.prepare(raw[:651], days=None)[0]
    assert np.allclose(a["ret"][1:651], b["ret"][1:651])


def test_the_split_note_is_the_same_with_a_holdout(tmp_path):
    from market_theory_engine import check

    g, n = np.random.default_rng(3), 400
    c, v = 30 * np.exp(np.cumsum(g.normal(0, 0.015, n))), g.lognormal(13, 0.2, n)
    c[200:] /= 7
    v[200:] *= 7
    o = np.r_[30.0, c[:-1]]
    o[200] /= 7
    day = pd.bdate_range("2022-01-03", periods=n, tz="UTC")
    d = pd.DataFrame({"ts": day, "open": o, "high": np.maximum(o, c) * 1.005, "low": np.minimum(o, c) * 0.995, "close": c, "volume": v})
    d.to_csv(tmp_path / "s.csv", index=False)
    for i, more in enumerate(({}, {"cost_bp": 5.0, "holdout_days": 60})):
        text = check.check(str(tmp_path / "s.csv"), out=str(tmp_path / f"o{i}"), card=False, **more)["summary"]
        assert "a split of 7 to 1. The split is taken out of the return" in text and "its own returns" not in text

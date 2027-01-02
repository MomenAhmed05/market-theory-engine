"""The leak guard: own columns that know the future are named, honest ones are not."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import check, leaks, view


def _table(kind: str, days=1500, seed=1):
    g = np.random.default_rng(seed)
    c = pd.Series(100 * np.exp(np.cumsum(g.normal(0, 0.012, days))))
    x = {"honest": lambda: c.pct_change(10), "forward": lambda: c.shift(-3) / c - 1 + g.normal(0, 0.01, days), "next bar": lambda: c.pct_change().shift(-1) + g.normal(0, 0.01, days), "scaled": lambda: (c - c.mean()) / c.std(),
         "ranks": lambda: c.rank(pct=True)}[kind]()
    return pd.DataFrame({"ts": pd.bdate_range("2015-01-01", periods=days, tz="UTC"), "close": c, "volume": 1e5, "x_sig": x})


@pytest.mark.parametrize("kind", ["forward", "next bar", "scaled", "ranks"])
def test_known_leaks_are_found_in_the_finished_table(kind):
    assert leaks.warned(mte.hygiene(_table(kind))["findings"])


def test_honest_columns_give_no_finding():
    for seed in range(20):
        r = mte.hygiene(_table("honest", seed=seed))
        assert r["tested"] == ["x_sig"] and not leaks.warned(r["findings"]) and r["not_testable"]


def test_a_split_is_not_a_leak():
    d = _table("honest").drop(columns="volume")
    d.loc[900:, "close"] /= 10
    assert not leaks.warned(mte.hygiene(d)["findings"])


def _one(n=600, seed=0):
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0, 0.01, n)))
    return pd.DataFrame({"ts": pd.date_range("2015-01-01", periods=n, tz="UTC"), "close": c, "volume": g.lognormal(18, 0.5, n) * 1e4, "up": c > np.r_[c[0], c[:-1]]})


LATE = {
    "text": lambda x: x.assign(z=np.where(x.close > x.close.mean(), "bull", "bear")),
    "category": lambda x: x.assign(z=pd.qcut(x.close, 4, labels=list("abcd"))),
    "tiny numbers": lambda x: x.assign(z=(x.close.pct_change().abs() / (x.close * x.volume)).rolling(21, center=True).mean()),
    "filled warm-up": lambda x: x.assign(z=x.close.rolling(20).mean().bfill()),
    "true or false": lambda x: x.assign(z=x.up.shift(-1, fill_value=False)),
}
PAST = {
    "text": lambda x: x.assign(z=np.where(x.close > x.close.expanding().mean(), "bull", "bear")),
    "tiny numbers": lambda x: x.assign(z=(x.close.pct_change().abs() / (x.close * x.volume)).rolling(21).mean()),
    "true or false": lambda x: x.assign(z=x.up & x.up.shift(1, fill_value=False)),
    "a Series": lambda x: (x.close / x.close.rolling(50).max()).rename("z"),
    "empty when short": lambda x: x.assign(z=x.close.rolling(20).mean() if len(x) >= 160 else np.nan),
}


@pytest.mark.parametrize("kind", LATE)
def test_replay_finds_leaks_of_every_shape(kind):
    q = mte.check_causal(LATE[kind], _one())
    assert (q["result"], q["column"]) == ("LOOKAHEAD", "z")


@pytest.mark.parametrize("kind", PAST)
def test_replay_blames_no_honest_shape(kind):
    assert mte.check_causal(PAST[kind], _one())["result"] == "NO_LOOKAHEAD_FOUND"


def test_replay_with_sorted_rows_dates_as_index_and_outside_columns():
    d = pd.concat([_one(300, i).assign(market=m) for i, m in enumerate("ABC")]).sort_values(["ts", "market"]).reset_index(drop=True)
    by = lambda k: lambda x: x.sort_values(["market", "ts"]).assign(z=lambda q: q.groupby("market").close.shift(k))
    assert mte.check_causal(by(5), d)["result"] == "NO_LOOKAHEAD_FOUND" and mte.check_causal(by(-1), d)["result"] == "LOOKAHEAD"
    lost = mte.check_causal(lambda x: by(5)(x).reset_index(drop=True), d)                       # the order is lost: no false alarm
    assert lost["result"] == "CANNOT_TEST" and "order" in lost["why"]
    week = lambda x: x.assign(z=x.close.resample("7D").last().shift(1).reindex(x.index, method="ffill"))
    assert mte.check_causal(week, _one().set_index("ts"))["result"] == "NO_LOOKAHEAD_FOUND"
    e = _one()
    late = e.close.shift(-1)
    q = mte.check_causal(lambda x: x.assign(z=late.iloc[: len(x)].to_numpy(), y=x.close.pct_change()), e)
    assert q["result"] == "CANNOT_TEST" and "z never changes" in q["why"]
    q = mte.check_causal(lambda x: x.assign(day=x.ts.dt.dayofweek, y=x.close.pct_change()), e)
    assert q["result"] == "NO_LOOKAHEAD_FOUND" and q["not_checked"] == ["day"]


def test_scan_and_check_show_the_warning_and_find_the_same_rules(tmp_path):
    bad, good = _table("forward"), _table("honest")
    R = mte.scan(bad, days=None)
    assert any("WARNING" in x and "may know the future" in x for x in view.patterns(R))
    bad.to_csv(tmp_path / "bad.csv", index=False)
    rec = check.check(str(tmp_path / "bad.csv"), out=str(tmp_path / "out"), card=False, report=True)
    assert rec["summary"].count("may know the future") == 1
    texts = [p.read_text(encoding="utf-8") for p in (tmp_path / "out").iterdir() if p.suffix in (".md", ".html")]
    assert texts and all("may know the future" in x for x in texts)
    assert not any("WARNING" in x for x in view.patterns(mte.scan(good, days=None)))
    assert "hygiene" not in mte.scan(good.drop(columns="x_sig"), days=None)


def _side_world(seed=0, n=600):
    """Daily prices of three symbols and a filing table with late restatements. Made-up data."""
    g = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n, tz="America/New_York")
    rows, filings = [], []
    for j, s in enumerate("ABC"):
        rows.append(pd.DataFrame({"ts": dates, "sym": s, "close": 40 * np.exp(np.cumsum(g.normal(0, 0.02, n)))}))
        for e in range(5 + j, n, 63):
            acc = dates[e] + pd.Timedelta(days=int(g.integers(30, 55))) + pd.Timedelta(minutes=int(g.integers(360, 1140)))
            book = float(g.lognormal(3, 0.3))
            filings.append((s, dates[e], acc, book))
            if g.random() < 0.15:
                filings.append((s, dates[e], acc + pd.Timedelta(days=int(g.integers(30, 200))), book * 0.5))
    data = pd.concat(rows).sort_values(["ts", "sym"]).reset_index(drop=True)
    return data, pd.DataFrame(filings, columns=["sym", "period_end", "accepted_at", "book"])


def _joined(d, table, on, when):
    left = pd.DataFrame({"sym": d["sym"].to_numpy(), "at": when.reset_index(drop=True), "i": np.arange(len(d))})
    right = table.sort_values(on, kind="stable")[["sym", on, "book"]]
    m = pd.merge_asof(left.sort_values("at", kind="stable"), right, left_on="at", right_on=on, by="sym").sort_values("i")
    return m["book"].set_axis(d.index)


_LATE = pd.Timedelta("15:30:00")


def _honest(d, t):
    return pd.DataFrame({"x_bm": _joined(d, t["filings"], "accepted_at", d["ts"] + _LATE) / d["close"]})


def _period_end(d, t):
    return pd.DataFrame({"x_bm": _joined(d, t["filings"], "period_end", d["ts"] + _LATE) / d["close"]})


def _restated(d, t):
    f = t["filings"].sort_values("accepted_at", kind="stable")
    f = f.assign(book=f.groupby(["sym", "period_end"])["book"].transform("last")).drop_duplicates(["sym", "period_end"])
    return pd.DataFrame({"x_bm": _joined(d, f, "accepted_at", d["ts"] + _LATE) / d["close"]})


def _same_day(d, t):
    f = t["filings"].assign(day=t["filings"]["accepted_at"].dt.normalize()).sort_values("accepted_at", kind="stable")
    return pd.DataFrame({"x_bm": _joined(d, f, "day", d["ts"]) / d["close"]})


@pytest.mark.parametrize("build", [_period_end, _restated, _same_day])
def test_replay_finds_a_wrong_join_date_in_a_side_table(build):
    for seed in range(3):
        data, f = _side_world(seed)
        r = mte.check_causal(build, data, side={"filings": (f, "accepted_at")}, asof="15:30:00")
        assert (r["result"], r["column"], r["table"]) == ("LOOKAHEAD", "x_bm", ["filings"]), r


def test_replay_blames_no_honest_side_join_and_the_old_call_misses_the_leak():
    for seed in range(3):
        data, f = _side_world(seed)
        assert mte.check_causal(_honest, data, side={"filings": (f, "accepted_at")}, asof="15:30:00")["result"] == "NO_LOOKAHEAD_FOUND"
    assert mte.check_causal(lambda d: _period_end(d, {"filings": f}), data)["result"] == "NO_LOOKAHEAD_FOUND"    # why side= exists
    r = mte.check_causal(lambda d, t: _honest(d, {"filings": f}), data, side={"filings": (f, "accepted_at")}, asof="15:30:00")
    assert r["result"] == "CANNOT_TEST" and "does not use" in r["why"]


def test_a_forgotten_asof_gives_a_hint_and_wrong_inputs_give_a_reason():
    data, f = _side_world(1)
    r = mte.check_causal(_honest, data, side={"filings": (f, "accepted_at")})
    assert r["result"] == "LOOKAHEAD" and "asof" in r["hint"]
    assert "hint" not in mte.check_causal(_period_end, data, side={"filings": (f, "accepted_at")}, asof="15:30")
    for side in ({}, f, {"filings": f}, {"filings": (f, "no_such")}):
        assert mte.check_causal(_honest, data, side=side)["result"] == "CANNOT_TEST"
    assert "asof" in mte.check_causal(_honest, data, side={"filings": (f, "accepted_at")}, asof="close")["why"]
    lists = f.assign(tags=[["a"]] * len(f))
    assert mte.check_causal(_honest, data, side={"filings": (lists, "accepted_at")}, asof="15:30")["result"] == "NO_LOOKAHEAD_FOUND"

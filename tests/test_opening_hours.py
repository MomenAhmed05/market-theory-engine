"""Markets with opening hours, and bars that do not start at a full step of the clock (US stocks: 09:30, 10:30 ...)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import api
from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import exact, exact_run
from market_theory_engine.stream import build_stream


def _hours(first: int, minutes: int, bars: int, days: int = 400) -> pd.DatetimeIndex:
    """``first``: minute of the day at which the first bar starts."""
    d = pd.bdate_range("2022-01-03", periods=days, tz="UTC")
    return pd.DatetimeIndex([x + pd.Timedelta(minutes=first + minutes * h) for x in d for h in range(bars)])


def _file(ts, seed=1, r=None) -> pd.DataFrame:
    r = np.random.default_rng(seed).normal(0, 0.004, len(ts)) if r is None else r
    return pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r)), "volume": 1e5})


def _panel(file):
    return exact_run.level_panel(build_stream(file, days=None), EngineConfig(), level_only=True)


@pytest.mark.parametrize("first,minutes,bars", [(870, 60, 7), (840, 60, 7), (60, 240, 5), (120, 240, 5), (15, 30, 12), (5, 15, 20)])
def test_every_grid_reaches_the_search(first, minutes, bars):
    ts = _hours(first, minutes, bars, 120)
    P = _panel(_file(ts))
    assert np.isfinite(P.r).sum() >= 0.75 * len(ts)          # the first bar of a day has no move before it
    k = np.flatnonzero(np.isfinite(P.r[:, 0]))
    assert set(P.ts_sec[k]) <= set(ts.as_unit("s").asi8)     # a row keeps the true time of its bar


@pytest.mark.parametrize("first,minutes,bars", [(870, 60, 7), (870, 30, 13), (870, 5, 78)])
def test_price_states_have_a_limit_when_the_market_closes(first, minutes, bars):
    P = _panel(_file(_hours(first, minutes, bars, 300)))
    sc = exact.ExactScanner(P, EngineConfig())
    sc.load_state("RET1")
    there = np.isfinite(sc.th["RET1"][:, 0, 0])              # one limit for each block of five days
    assert there[len(there) // 2 :].all()                    # after the warm-up every block has one (before the repair: none)
    assert 0 < exact.bars_of_a_day(P)[0] < P.bpd / 2


def test_round_the_clock_keeps_the_old_minimum():
    P = _panel(_file(pd.date_range("2022-01-03", periods=24 * 150, freq="h", tz="UTC")))
    assert exact.bars_of_a_day(P).tolist() == [P.bpd] and P.ts_sec[0] % 3600 == 0


def test_same_prices_same_answer_at_the_full_hour_and_at_half_past():
    g = np.random.default_rng(3)
    r = g.normal(0, 0.004, 400 * 7)
    r[np.arange(len(r)) % 7 == 3] += 0.002                   # the fourth bar of each day rises
    got = [api.scan(_file(_hours(m, 60, 7), r=r), exact=True)["accepted"] for m in (840, 870)]
    assert [x["program"]["slot"] for x in got[0]] == ["17:00"] and [x["program"]["slot"] for x in got[1]] == ["17:30"]
    assert got[0][0]["p"] == pytest.approx(got[1][0]["p"], abs=1e-3)

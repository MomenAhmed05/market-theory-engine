"""The last rows of a forecast: every bar of the table is there, and the variance of the next hours is right."""
import numpy as np
import pandas as pd
import pytest

from market_theory_engine import api


def _file(minutes, days, seed=1, busy=1.0) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    n = days * 1440 // minutes
    hour = (np.arange(n) * minutes // 60) % 24
    r = g.standard_t(5, n) * 0.001 * np.where(hour >= 12, busy, 1.0)
    return pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=n, freq=f"{minutes}min", tz="UTC"), "close": 100 * np.exp(np.cumsum(r))})


@pytest.mark.parametrize("minutes", [5, 15, 60, 240])
def test_forecast_reaches_the_last_bar_of_an_unfinished_day(minutes, monkeypatch):
    from market_theory_engine.stream import build_stream

    per_day = 1440 // minutes
    d = _file(minutes, days=160 if minutes >= 60 else 70)
    d = d.iloc[: len(d) - per_day // 2]                                      # the last day stops at noon
    new = api.forecast(d, days=None, horizons=(2,))
    assert new["ts"].iloc[-1] == d["ts"].iloc[-1] and np.isfinite(new.iloc[-per_day // 2:, 1:].to_numpy(float)).all()
    monkeypatch.setattr(api, "build_stream", lambda *a, keep_incomplete_last_day=False, **k: build_stream(*a, **k))      # as before
    old = api.forecast(d, days=None, horizons=(2,))
    assert old["ts"].iloc[-1] < d["ts"].iloc[-1].normalize() and len(new) == len(old) + per_day // 2
    pd.testing.assert_frame_equal(new.iloc[: len(old)], old, check_exact=False, rtol=1e-12)
    s = build_stream(d, days=None)                                          # the search still sees whole days only
    assert s.ts[-1] < d["ts"].iloc[-1].normalize()


@pytest.mark.parametrize("minutes", [15, 60])
def test_variance_of_the_next_hours_does_not_depend_on_where_the_table_ends(minutes):
    """Afternoons are four times as wild as mornings. A table that ends at midnight must know that the next hours are quiet."""
    h, days = 360 // minutes, 160 if minutes == 60 else 80
    d = _file(minutes, days, busy=4.0)
    cut = len(d) - 7 * 1440 // minutes                                       # same table, one week shorter; both end at midnight
    long, short = (api.forecast(x, days=None, horizons=(h,)) for x in (d, d.iloc[:cut]))
    k = f"var_{h}_bp2"
    a, b = (float(f.loc[f["ts"] == d["ts"].iloc[cut - 1], k].iloc[0]) for f in (long, short))
    assert b == pytest.approx(a, rel=0.10)

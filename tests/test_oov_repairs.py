"""Rules of the custom search (--oov): their bars, and features that never look ahead."""
import numpy as np
import pandas as pd
import pytest

from market_theory_engine.discovery import oov
from market_theory_engine.discovery.program import episode_bars
from market_theory_engine.stream import build_stream


def _stream(n: int = 20000, seed: int = 1, oi_from: int = 0):
    g = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    r = g.standard_t(5, n) * 1e-3
    oi = 1e6 * np.exp(np.cumsum(g.standard_normal(n) * 1e-3))
    oi[:oi_from] = np.nan
    return build_stream(pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r)), "flow": g.standard_normal(n), "volume": g.lognormal(8, 1, n),
                                      "oi": oi}), days=None)


def _grids(s, seed: int = 2) -> dict:
    g = np.random.default_rng(seed)
    n = s.ts.size
    return {k: {"z": g.standard_normal(n), "nu": np.full(n, 6.0)} for k in ("r", "f")}


@pytest.mark.parametrize("feature", ["f0", "z0"])
def test_bars_of_a_finding_need_the_forecast_and_are_the_right_ones(feature):
    s = _stream()
    G = _grids(s)
    rule = {"feature": feature, "thr": 1.5, "side": 1, "w_post": 3, "kernel": "PRICE+"}
    want = oov.episode_bars_for_grids(s, rule, G)
    assert want.size > 100
    item = {"family": "OOV", "program": rule}
    assert np.array_equal(episode_bars(s, item, grids=G), want)
    assert np.array_equal(episode_bars(s, {**item, "bars": want}), want)
    with pytest.raises(ValueError, match="grids"):              # it used to stop with KeyError (flow) or to use a forecast of zeros (price)
        episode_bars(s, item)


def test_features_do_not_change_when_later_bars_change():
    n, T = 20000, 11000
    a, G = _stream(n, oi_from=800), _grids(_stream(n))
    g = np.random.default_rng(9)
    b = _stream(n, oi_from=800)
    for name in ("r", "f", "close", "volume", "oi"):
        v = np.array(getattr(b, name), dtype=float)
        v[T:] = v[T:] * np.exp(g.standard_normal(v.size - T))
        object.__setattr__(b, name, v)
    zr, zf = G["r"]["z"], G["f"]["z"]
    zr2, zf2 = zr.copy(), zf.copy()
    zr2[T:], zf2[T:] = 0.5, -0.5
    A, B = oov.build_features(a, zr, zf), oov.build_features(b, zr2, zf2)
    pd.testing.assert_frame_equal(A.iloc[:T], B.iloc[:T], check_exact=False, atol=1e-9)


def test_a_late_open_interest_column_gives_no_later_value_and_no_lost_rows():
    n = 20000
    s = _stream(n, oi_from=800)
    G = _grids(s)
    F = oov.build_features(s, G["r"]["z"], G["f"]["z"])
    assert (F["doi6"].iloc[600:800] == 0).all()                 # nothing known yet: no change
    assert F.iloc[600:].notna().all(axis=1).mean() > 0.99
    import inspect
    assert "bfill" not in inspect.getsource(oov)

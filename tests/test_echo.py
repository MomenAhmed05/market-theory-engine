"""One edge is reported once: rules that a stronger rule explains are its echoes. A second real edge must never become one."""

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import view
from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import echo, exact
from market_theory_engine.stream import build_stream

N = 288 * 240
TOD = np.arange(N) % 288
CFG = EngineConfig(exact=True)


def _cycle(period, phase, width, sign):
    return {"family": "EXACT-CYCLE", "sign": float(sign), "program": {
        "period_bars": period, "phase_bar": phase, "w_post": width, "target": "PRICE", "kernel": "PRICE" + ("+" if sign > 0 else "-")}}


def _clock(slot, width, sign):
    return {"family": "CLOCK-LOC", "actor": [f"DAILY_{slot // 12:02d}:{slot % 12 * 5:02d}", "PRICE" + ("+" if sign > 0 else "-"), width],
            "clock": f"DAILY_{slot // 12:02d}:{slot % 12 * 5:02d}"}


def _mark(effect, items, seed=0):
    z = np.random.default_rng(seed).normal(0, 1, N) + effect
    z -= z.mean()                                                           # the forecast knows the average move, and nothing more
    df = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=N, freq="5min"), "ret": z * 1e-4, "close": 100 * np.exp(np.cumsum(z * 1e-4))})
    s = build_stream(df)
    none = np.full(N, np.nan)
    grids = {"r": {"z": z, "nu": np.full(N, 30.0), "mu": np.zeros(N), "sig": np.ones(N)}, "f": dict.fromkeys(("z", "nu", "mu", "sig"), none)}
    P = exact.build_panel({"market": s}, {"market": grids})
    return echo.mark(s, CFG, grids, P, items, int(s.ts_sec[N * 2 // 3]))


def test_the_quiet_part_of_a_cycle_is_an_echo():
    on = (np.arange(N) - 11) % 62 < 6
    main, half, late = _mark(0.9 * on, [_cycle(62, 11, 6, 1), _cycle(31, 20, 6, -1), _cycle(62, 13, 6, 1)])
    assert main["main"] is None and half["alone"] > 3
    assert half["main"] == 0 and late["main"] == 0


@pytest.mark.parametrize("second", [1, -1])
def test_a_second_real_clock_rule_close_by_is_not_an_echo(second):
    effect = 0.35 * ((TOD >= 100) & (TOD < 106)) + second * 0.30 * ((TOD >= 109) & (TOD < 115))
    a, b = _mark(effect, [_clock(100, 6, 1), _clock(109, 6, second)])
    assert a["main"] is None and b["main"] is None


def test_a_real_clock_rule_beside_a_cycle_is_not_an_echo():
    effect = 0.45 * ((np.arange(N) - 11) % 62 < 6) + 0.35 * ((TOD >= 100) & (TOD < 106))
    a, b, c = _mark(effect, [_cycle(62, 11, 6, 1), _clock(100, 6, 1), _cycle(31, 20, 6, -1)])
    assert a["main"] is None and b["main"] is None and c["main"] == 0


def test_rules_that_cannot_be_asked_again_stay():
    on = (np.arange(N) - 11) % 62 < 6
    out = _mark(0.45 * on, [_cycle(62, 11, 6, 1), {"family": "OOV", "program": {"kernel": "PRICE+"}}])
    assert out[1] is None
    assert _mark(0.45 * on, []) == []


def test_an_echo_is_shown_under_its_main_rule_and_not_counted():
    def item(p, **k):
        return {"family": "PERIODIC", "period_bars": p, "period_hours": p / 12, "phase_bar": 1, "kernel": "PRICE+", "w_post": 3, "p": 1e-6, "G": 9.0, **k}

    res = {"accepted": [item(62, echo={"main": None, "alone": 9.0, "left": 9.0}), item(31, echo={"main": 0, "alone": 6.0, "left": 0.3}),
                        item(45, echo={"main": None, "alone": 5.0, "left": 5.0})]}
    lines = view.patterns(res)
    text = "\n".join(lines)
    assert "2 confirmed, and 1 echo of them" in text and text.count("echo:") == 1 and "5% of its strength is its own" in text
    assert text.index("echo:") < text.index("  2  ")
    assert "3 confirmed" in "\n".join(view.patterns({"accepted": [{k: v for k, v in x.items() if k != "echo"} for x in res["accepted"]]}))


def test_a_rule_against_the_forecast_only_is_set_aside():
    """The forecast expects a fall that does not come: the forecast error rises, the price does not."""
    on = (TOD >= 100) & (TOD < 106)
    g = np.random.default_rng(3)
    x = g.normal(0, 1, N)
    df = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=N, freq="5min"), "ret": x * 1e-4, "close": 100 * np.exp(np.cumsum(x * 1e-4))})
    s = build_stream(df)
    for mean, only in ((-0.5, True), (0.0, False)):
        r = x if only else x + 0.5 * on
        s.r = r.copy()
        grids = {"r": {"z": r - mean * on, "nu": np.full(N, 30.0), "mu": mean * on, "sig": np.ones(N)},
                 "f": dict.fromkeys(("z", "nu", "mu", "sig"), np.full(N, np.nan))}
        P = exact.build_panel({"market": s}, {"market": grids})
        e = echo.mark(s, CFG, grids, P, [_clock(100, 6, 1)], int(s.ts_sec[N * 2 // 3]))[0]
        assert e["alone"] > 4 and e["forecast_only"] is only


def test_rules_set_aside_are_not_counted_and_the_reader_is_warned():
    x = {"family": "PERIODIC", "period_bars": 62, "period_hours": 62 / 12, "phase_bar": 1, "kernel": "PRICE+", "w_post": 3, "p": 1e-6, "G": 9.0,
         "echo": {"main": None, "alone": 5.0, "left": 5.0, "in_returns": -1.0, "forecast_only": True}}
    t = "\n".join(view.patterns({"accepted": [x]}))
    assert "none confirmed" in t and "set aside" in t and "do not trade it" in t


def test_clock_return_rules_name_their_direction():
    from market_theory_engine import describe
    from market_theory_engine.check import plain

    x = {"family": "CLOCK-RET", "program": {"slot_bar": 0, "slot": "00:00", "zone": "UTC", "T": 288, "kernel": "PRICE", "mode": "in", "w": 2}}
    assert "moves against" in plain({**x, "sign": -1.0}) and "follows" in plain({**x, "sign": 1.0}) and "against" in describe({**x, "sign": -1.0})

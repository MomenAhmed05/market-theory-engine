"""Tests for break dating, autocorrelation block permutation, out-of-vocabulary discovery, and panel unwind."""
from __future__ import annotations

import numpy as np
import pandas as pd

from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import dating, oov
from market_theory_engine.panel import unwind
from market_theory_engine.stream import build_stream


def test_cusum_autocorr_uses_block_perm():
    rng = np.random.default_rng(4)
    n = 300
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.6 * u[t - 1] + rng.normal()
    res = dating.cusum_date(u, rng_seed=7, n_perm=100)
    assert res is not None
    assert res["block_len"] == 5
    assert res["r1"] > 0.15
    assert len(res["ci90_idx"]) == 2


def test_segment_selective_detects_and_dates_transient_clock():
    """Clock rule active only on days 0..200 of 730 (27% activity) -> detected and dated <= 10d."""
    rng = np.random.default_rng(314)
    nd = 730
    ts = pd.date_range("2022-01-01", periods=nd * 288, freq="5min", tz="UTC")
    z = rng.standard_t(6, size=ts.size)
    tod = np.asarray(ts.hour * 12 + ts.minute // 5)
    day_i = np.repeat(np.arange(nd), 288)
    mask = (tod == 168) & (day_i < 200)
    z[mask] += 1.5
    ret = z * 0.0005
    df = pd.DataFrame({"ts": ts, "close": 100.0 * np.exp(np.cumsum(ret)), "ret": ret})
    s = build_stream(df, days=None)
    clocks = [(f"DAILY_{h:02d}:00", s.tod_UTC == h * 12) for h in range(24)]
    base_r = {
        "z": z,
        "nu": np.full(ts.size, 6.0),
        "mu": np.zeros(ts.size),
        "sig": np.full(ts.size, 5.0),
    }
    cfg = EngineConfig(alpha=0.02)
    seg = dating.segment_scan_clock(
        s, base_r, cfg, clocks_override=clocks, alpha_family=0.02,
        tail_gpd={"frac": 0.1, "n0": 100}, use_hier_prior=False,
    )
    assert seg["accepted"], f"segment_scan missed 27%-active clock: {seg}"
    acc = seg["accepted"][0]
    assert acc["clock"] == "DAILY_14:00"
    d = dating.date_program(s, z, np.full(ts.size, np.nan), acc, alpha=0.02, n_perm=200)
    assert d is not None and d["declared"] is True
    assert d["direction"] == "stops"
    assert abs(d["day_index"] - 200) <= 10, f"dating error: got day {d['day_index']}, true 200"


def test_oov_detects_planted_nonlinear_and_stays_silent_on_noise():
    """Out-of-vocabulary family recovers a planted 2-feature interaction and stays silent on pure t noise."""
    rng = np.random.default_rng(777)
    n = 150 * 288
    ts = pd.date_range("2023-01-01", periods=n, freq="5min", tz="UTC")
    z_noise = rng.standard_t(6, size=n)
    f_noise = rng.normal(0.0, 1.0, size=n)
    z_plant = z_noise.copy()
    trig = np.r_[False, (z_noise[:-1] > 1.0) & (f_noise[:-1] > 1.0)]
    z_plant[trig] += 2.0
    r_hit = z_plant * 0.0005
    r_nul = z_noise * 0.0005
    df_hit = pd.DataFrame({"ts": ts, "close": 100.0 * np.exp(np.cumsum(r_hit)), "ret": r_hit, "flow": f_noise})
    df_nul = pd.DataFrame({"ts": ts, "close": 100.0 * np.exp(np.cumsum(r_nul)), "ret": r_nul, "flow": f_noise})
    s_hit = build_stream(df_hit, days=None)
    s_nul = build_stream(df_nul, days=None)
    grids_hit = {
        "r": {"z": z_plant, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 5.0)},
        "f": {"z": f_noise, "nu": np.full(n, 8.0), "mu": np.zeros(n), "sig": np.ones(n)},
    }
    grids_nul = {
        "r": {"z": z_noise, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 5.0)},
        "f": {"z": f_noise, "nu": np.full(n, 8.0), "mu": np.zeros(n), "sig": np.ones(n)},
    }
    res_hit = oov.run_oov_v2(s_hit, grids_hit, alpha_oov=0.05, n_null=99, seed=11)
    assert res_hit["accepted"] is True, f"OOV missed planted interaction: {res_hit['heads']}"
    assert res_hit["heads"]["loc"]["passed"] is True

    res_nul = oov.run_oov_v2(s_nul, grids_nul, alpha_oov=0.05, n_null=99, seed=11)
    assert res_nul["accepted"] is False, f"OOV false accept on pure noise: {res_nul['heads']}"


def test_panel_unwind_detection_and_causality():
    rng = np.random.default_rng(42)

    # Plant 3-day hidden seller (amp=0.35) in 12-day panel of 100 assets
    Zh_sell = rng.normal(0.0, 1.0, size=(12, 6, 100))
    w = rng.normal(0.0, 1.0, size=100)
    Zh_sell[4:7] += 0.35 * w[None, None, :]
    res_sell = unwind.scan_panel(Zh_sell, max_days=5, z_clip=6.0)
    assert res_sell["detected"] is True
    assert res_sell["best"]["unwind_minus_shock"] > 10.0
    corr = float(np.corrcoef(res_sell["best"]["holdings"], w)[0, 1])
    assert corr > 0.7

    # Single-hour shock must NOT be detected, and must strongly lose to GENERIC SHOCK on its window
    Zh_shock = rng.normal(0.0, 1.0, size=(12, 6, 100))
    Zh_shock[5, 2] += 1.5 * w
    res_shock = unwind.scan_panel(Zh_shock, max_days=5, z_clip=6.0)
    assert res_shock["detected"] is False
    w_shock = unwind.window_gain(Zh_shock[5:6].reshape(6, -1), 1, 12, hours_per_day=6)
    assert w_shock["unwind_minus_shock"] < -5.0

    # Residualizer strict causality (future mutation test)
    R1 = rng.normal(0.0, 0.01, size=(40, 6, 30))
    R2 = R1.copy()
    R2[30:] = 10.0
    Z1 = unwind.residualize_panel(R1, hours_per_day=6, min_history_days=15, z_clip=6.0)
    Z2 = unwind.residualize_panel(R2, hours_per_day=6, min_history_days=15, z_clip=6.0)
    assert np.array_equal(np.nan_to_num(Z1[:30], nan=-999.0), np.nan_to_num(Z2[:30], nan=-999.0))


def test_panel_reversion_filter_separates_unwind_from_reprice():
    """LOO-direction reversion filter accepts rebounding forced unwinds and rejects permanent repricing."""
    rng = np.random.default_rng(101)
    Hh = 40 * 6
    nb = 20 * 6
    N = 120
    E = rng.normal(0.0, 1.0, size=(Hh + nb, N))
    w = rng.normal(0.0, 0.45, size=N)

    E_rep = E.copy()
    E_rep[Hh + 24 : Hh + 36] += w[None, :]

    E_unw = E.copy()
    g = unwind._flow_profile(2, 0.65, 10.0, "exp", False, 48, 6)
    E_unw[Hh + 24 : Hh + 72] += np.outer(g, w)

    sc_unw = unwind.reversion_score(E_unw[Hh:], 24, 12, now=nb, history=E_unw[:Hh], max_days=4, hours_per_day=6)
    sc_rep = unwind.reversion_score(E_rep[Hh:], 24, 12, now=nb, history=E_rep[:Hh], max_days=4, hours_per_day=6)
    assert sc_unw is not None and sc_rep is not None
    assert sc_unw > unwind.DEFAULT_REVERSION_THRESHOLD and sc_rep < unwind.DEFAULT_REVERSION_THRESHOLD

    res_unw = unwind.scan_panel(E_unw[Hh:], max_days=4, hours_per_day=6, reversion_filter=True, history_panel=E_unw[:Hh])
    res_rep = unwind.scan_panel(E_rep[Hh:], max_days=4, hours_per_day=6, reversion_filter=True, history_panel=E_rep[:Hh])
    assert res_unw["detected"] is True
    assert res_rep["detected"] is False


def test_panel_filter_does_not_retry_parts_of_a_rejected_window():
    """News that moves prices for 3 days and stays: the filter must judge the best window once, not each weaker part of it."""
    false, found = 0, 0
    for seed in range(20):
        g = np.random.default_rng(seed)
        x, w, d = g.standard_normal((60 * 6, 150)), g.standard_normal(150), 54
        x[d * 6:(d + 3) * 6] += 0.3 * w
        news = x[: (d + 5) * 6].copy()
        x[(d + 3) * 6:(d + 5) * 6] -= 0.225 * w
        false += unwind.scan_panel(news, reversion_filter=True)["detected"]
        found += unwind.scan_panel(x[: (d + 5) * 6], reversion_filter=True)["detected"]
    assert false <= 6 and found >= 18


def test_scan_panel_raw_short_panel_raises_instead_of_silent_false():
    """A raw return panel with <= min_history_days leaves zero usable days and must raise ValueError, not silently return detected=False."""
    import pytest

    rng = np.random.default_rng(7)
    short_raw = rng.normal(0.0, 0.01, size=(15 * 6, 40))
    with pytest.raises(ValueError, match="too little history"):
        unwind.scan_panel(short_raw, hours_per_day=6, already_standardized=False, min_history_days=20)


def test_panel_faint_push_needs_a_clearer_return():
    """The filter lets the search accept a push below 0 bits, never loses a seller of the strict search, and stays quiet on empty panels."""
    strict, loose, empty = 0, 0, 0
    for seed in range(24):
        g = np.random.default_rng(seed)
        x, w = g.standard_normal((45 * 6, 150)), g.standard_normal(150)
        empty += unwind.scan_panel(x, reversion_filter=True)["detected"]
        x[40 * 6:43 * 6] += 0.2 * w
        x[43 * 6:45 * 6] -= 0.18 * w
        a = unwind.scan_panel(x, reversion_filter=True, threshold_bits=0.0)["detected"]
        c = unwind.scan_panel(x, reversion_filter=True)["detected"]
        assert c or not a
        strict, loose = strict + a, loose + c
    assert loose > strict and empty <= 1

"""Discovery tests: zero-global concurrency, holiday-block shift safety, week-shift check, DATED+VOL."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import pandas as pd

from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import families, fitting, nulls
from market_theory_engine.stream import build_stream


def test_fitting_zero_global_concurrency():
    """Concurrent calls with different prior_n0 must never corrupt one another."""
    rng = np.random.default_rng(12)
    n = 3000
    z = rng.standard_t(5, size=n)
    nu = np.full(n, 5.0)
    blk = np.repeat(np.arange(6), 500)
    idx = np.arange(0, n, 11)
    z[idx] += 0.9

    ref_0 = fitting.fit(z, nu, blk, loc_cols=[(idx, np.ones(idx.size))], prior_n0=0.0).total
    ref_50 = fitting.fit(z, nu, blk, loc_cols=[(idx, np.ones(idx.size))], prior_n0=50.0).total
    assert abs(ref_0 - ref_50) > 0.1

    def _run(n0: float) -> tuple[float, float]:
        return n0, fitting.fit(z, nu, blk, loc_cols=[(idx, np.ones(idx.size))], prior_n0=n0).total

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run, [0.0, 50.0] * 10))
    for n0, tot in results:
        expected = ref_0 if n0 == 0.0 else ref_50
        assert abs(tot - expected) < 1e-12


def test_sample_non_day_shifts_holiday_block_no_hang():
    """Short holiday-length blocks (e.g. 2 days = 576 bars) must return valid shifts quickly."""
    rng = np.random.default_rng(7)
    for n_bars in (575, 576, 577, 288, 100, 2000):
        t0 = time.perf_counter()
        sh = nulls.sample_non_day_shifts(rng, n_bars=n_bars, day_bars=288, guard_bars=12, count=200)
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"slow shift sampling ({dt:.3f}s) for n_bars={n_bars}"
        assert sh.size == 200
        assert np.all((sh >= 1) & (sh < n_bars))


def test_whole_week_shift_check():
    res_week = nulls.whole_week_shift_check(lambda sh: 10.0, obs_gain=12.0, bars_per_week=2016)
    assert res_week["week_linked_flag"] is True
    res_day = nulls.whole_week_shift_check(lambda sh: 1.0, obs_gain=12.0, bars_per_week=2016)
    assert res_day["week_linked_flag"] is False


def test_dated_vol_recovers_first_friday_and_rejects_null():
    """DATED with VOL kernel recovers a planted First-Friday 13:30 UTC volatility spike."""
    rng = np.random.default_rng(2026)
    ts = pd.date_range("2022-01-01", periods=540 * 288, freq="5min", tz="UTC")
    z = rng.standard_t(6, size=ts.size)
    ret = z * 0.0005
    df_null = pd.DataFrame({"ts": ts, "close": 100.0 * np.exp(np.cumsum(ret)), "ret": ret})
    s_null = build_stream(df_null, days=None)
    blk = np.where(s_null.presample, -1, s_null.block - s_null.block[~s_null.presample].min()).astype(np.int64)
    nu = np.full(ts.size, 6.0)
    cfg = EngineConfig(alpha=0.02, dated_vol=True, families=("DATED",))

    dow = np.asarray(ts.day_of_week)
    dom = np.asarray(ts.day)
    tod = np.asarray(ts.hour * 12 + ts.minute // 5)
    ticks = np.flatnonzero((dow == 4) & (dom <= 7) & (tod == (13 * 60 + 30) // 5))
    z_plant = z.copy()
    for t in ticks:
        z_plant[t + 1 : t + 13] *= 4.0

    r_hit = families.run_dated(s_null, z_plant, nu, blk, s_null.valid, cfg, n_fam=1)
    assert r_hit["accepted"] is True, f"DATED+VOL missed planted spike: {r_hit}"
    assert r_hit["best"]["day_set"] == "FIRST_FRIDAY"
    assert r_hit["best"]["kernel"] == "VOL"
    assert r_hit["best"]["slot"] == "13:30"

    r_null = families.run_dated(s_null, z, nu, blk, s_null.valid, cfg, n_fam=1)
    assert r_null["accepted"] is False, f"DATED+VOL false accept on pure noise: {r_null}"

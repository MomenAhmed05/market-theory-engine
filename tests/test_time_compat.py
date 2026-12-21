"""Verify pandas 2 (ns) and pandas 3 (us) timestamp immunity across all bar sizes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import api, day_index_from_ts, infer_bar_steps, to_epoch_sec
from market_theory_engine.config import EngineConfig


def _make_bars(freq: str, n_bars: int, unit: str = "ns", seed: int = 42) -> pd.DataFrame:
    ts = pd.date_range("2023-01-01", periods=n_bars, freq=freq, tz="UTC")
    if hasattr(ts, "as_unit"):
        ts = ts.as_unit(unit)
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(5, size=n_bars) * 0.001
    close = 100.0 * np.exp(np.cumsum(ret))
    return pd.DataFrame({"ts": ts, "close": close, "ret": ret})


@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("freq,expected_step,n_bars", [
    ("5min", 1, 70 * 288),
    ("15min", 3, 70 * 96),
    ("60min", 12, 70 * 24),
    ("240min", 48, 80 * 6),
    ("1D", 288, 180),
])
def test_bar_steps_and_day_index_both_units(unit, freq, expected_step, n_bars):
    df = _make_bars(freq, n_bars, unit=unit)
    ts = pd.DatetimeIndex(df["ts"])
    assert infer_bar_steps(ts) == expected_step
    sec = to_epoch_sec(ts)
    assert np.all(np.diff(sec) > 0)
    days = day_index_from_ts(ts)
    expected_days = int((ts.max().normalize() - ts.min().normalize()).days) + 1
    assert np.unique(days).size == expected_days


@pytest.mark.parametrize("unit", ["ns", "us"])
@pytest.mark.parametrize("freq,n_bars", [
    ("5min", 70 * 288),
    ("60min", 70 * 24),
    ("1D", 180),
])
def test_forecast_finite_both_units_and_bar_sizes(unit, freq, n_bars):
    df = _make_bars(freq, n_bars, unit=unit, seed=7)
    cfg = EngineConfig(bstar_members=("B1MT", "B2C"), bstar_zones=("UTC",))
    fc, meta = api.forecast(df, days=365, horizons=(1, 12), config=cfg, return_meta=True)
    assert len(fc) > 20, f"expected finite forecasts for {freq}/{unit}, got {len(fc)}"
    assert np.isfinite(fc["mu_bp"]).all()
    assert np.isfinite(fc["sigma_bp"]).all() and (fc["sigma_bp"] > 0).all()
    assert np.isfinite(fc["var_12_bp2"]).all() and (fc["var_12_bp2"] > 0).all()
    assert meta["B_star"]["r"]


def test_describe_periodic_flat_and_nested():
    flat = {"family": "PERIODIC", "period_bars": 14, "phase_bar": 3, "kernel": "VOL", "w_post": 6, "sign": 0}
    nested = {"family": "PERIODIC", "program": {"P": 14, "phase": 3, "kernel": "VOL", "w_post": 6, "sign": 0}}
    s1 = api.describe(flat)
    s2 = api.describe(nested)
    assert s1 == s2
    assert "14 bars" in s1 and "phase 3" in s1 and "VOL" in s1

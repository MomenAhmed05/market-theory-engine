import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import cli


def _bars(days, seed=0):
    n = days * 288
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n)))
    return pd.DataFrame({"timestamp": ts, "close": close})


def test_prepare_derives_returns_and_columns():
    df = _bars(70)
    out, meta = mte.prepare(df, days=70)
    assert list(out.columns) == ["ts", "close", "ret", "flow", "volume", "oi"]
    assert len(out) == len(df)
    assert int(out["ret"].notna().sum()) == len(df) - 1
    assert out["flow"].isna().all()
    assert meta["days"] == 70 and meta["n_bars"] == len(df)


def test_prepare_truncates_to_last_days():
    df = _bars(120)
    out, meta = mte.prepare(df, days=90)
    span = out["ts"].max().tz_convert("UTC").normalize() - out["ts"].min().tz_convert("UTC").normalize()
    assert span.days == 89
    assert meta["n_bars"] == 90 * 288


def test_prepare_keeps_optional_columns_and_calendar():
    df = _bars(70)
    df["flow"] = np.linspace(-1, 1, len(df))
    df["volume"] = 10.0
    df["oi"] = 1000.0
    df["cal_CPI"] = 0.0
    df.loc[df["timestamp"].dt.hour == 13, "cal_CPI"] = 1.0
    out, _ = mte.prepare(df, days=70)
    assert out["flow"].notna().all() and out["oi"].notna().all()
    assert "cal_cpi" in out.columns


def test_prepare_errors():
    with pytest.raises(ValueError):
        mte.prepare(_bars(30), days=30)                     # too short
    bad = _bars(70).drop(columns=["close"])
    with pytest.raises(ValueError):
        mte.prepare(bad)                                     # no close or ret
    no_ts = _bars(70).drop(columns=["timestamp"])
    with pytest.raises(ValueError):
        mte.prepare(no_ts)                                   # no timestamp


def test_describe_programs():
    assert "clock 14:00" in mte.describe(
        {"family": "CLOCK-LOC", "actor": ["DAILY_14:00", "PRICE+", 3]})
    assert "period" in mte.describe(
        {"family": "PERIODIC", "program": {"P": 14, "phase": 0, "kernel": "PRICE", "w_post": 3}})
    assert "state" in mte.describe(
        {"family": "STATE-X", "program": {"state": "TRET_288", "kernel": "PRICE", "w_post": 6}})


def test_cli_version():
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0


def _bars_at(freq, days=70):
    import numpy as np
    import pandas as pd
    ts = pd.date_range("2024-01-01", periods=int(days * pd.Timedelta("1D") / pd.Timedelta(freq)), freq=freq, tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, ts.size)))})


def test_prepare_accepts_coarser_bars_and_reports_bar_size():
    from market_theory_engine import api
    _f, meta = api.prepare(_bars_at("60min"))
    assert meta["bar_minutes"] == 60


def test_prepare_refuses_bars_finer_than_5_minutes():
    import pytest
    from market_theory_engine import api
    with pytest.raises(ValueError, match="5-minute"):
        api.prepare(_bars_at("1min", days=61))


def test_prepare_refuses_off_grid_timestamps():
    import pandas as pd
    import pytest
    from market_theory_engine import api
    df = _bars_at("5min")
    df["ts"] = df["ts"] + pd.Timedelta(minutes=2)
    with pytest.raises(ValueError, match="5-minute mark"):
        api.prepare(df)


def test_forecast_works_without_flow_column():
    """Flow is optional: a returns-only table uses the returns-only background (no flow term)."""
    import market_theory_engine as mte
    fc = mte.forecast(_bars_at("5min", days=62))
    assert len(fc.dropna()) > 0 and {"mu_bp", "sigma_bp", "dof"} <= set(fc.columns)


def test_state_value_absf1():
    """1.2.2 fix: the confirm stage recomputes an accepted ABSF1 state (|previous-bar flow shock|); 1.2.1 raised
    KeyError 'ABSF1' there."""
    from market_theory_engine._engine.family_periodic_state import state_value
    zf = np.array([0.5, -2.0, 1.0, np.nan])
    v = state_value({}, np.zeros(4), zf, "ABSF1")
    assert np.isnan(v[0]) and np.allclose(v[1:], [0.5, 2.0, 1.0])

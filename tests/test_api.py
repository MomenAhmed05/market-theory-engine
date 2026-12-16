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

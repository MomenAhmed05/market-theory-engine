"""Tables written in the usual different ways give the same prices; good tables stay exactly the same; doubts are named."""

import numpy as np
import pandas as pd
import pytest

from market_theory_engine.intake import tidy
from market_theory_engine.stream import _read_any, prepare_frame

N = 700
DAY = pd.bdate_range("2020-01-01", periods=N)
PX = 1000 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, N))).round(6)
PX = PX.round(4)


def _table(**k):
    return pd.DataFrame({"Date": DAY.strftime("%Y-%m-%d"), "Close": PX, **k})


def _same(path_or_df):
    df, name = _read_any(path_or_df)
    f, meta = prepare_frame(path_or_df, days=None)
    assert len(f) == N and np.allclose(f["close"], PX, atol=0.006) and (f["ts"].dt.tz_localize(None).to_numpy() == DAY.to_numpy()).all()
    return meta["notes"]


def test_good_table_is_unchanged(tmp_path):
    f = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=900, freq="5min", tz="UTC"), "close": 100 + np.arange(900) * 0.01,
                      "volume": np.arange(900), "x_a": np.arange(900) * 0.5, "other": "text"})
    g = tidy(f)
    pd.testing.assert_frame_equal(f, g)
    assert g.attrs["notes"] == []
    assert _same(_table()) == []


@pytest.mark.parametrize("name,make,word", [
    ("semicolon", lambda p: _table(Close=[f"{v:.4f}".replace(".", ",") for v in PX]).to_csv(p, sep=";", index=False), "separated"),
    ("dollar", lambda p: _table(Close=[f"${v:,.2f}" for v in PX]).to_csv(p, index=False), "text"),
    ("german", lambda p: _table(Close=[f"{v:,.2f}".translate(str.maketrans(",.", ".,")) for v in PX]).to_csv(p, sep=";", index=False), "text"),
    ("dayfirst", lambda p: _table(Date=DAY.strftime("%d/%m/%Y")).to_csv(p, index=False), "day first"),
    ("millis", lambda p: _table(Date=[int(t.timestamp() * 1000) for t in DAY]).to_csv(p, index=False), "milliseconds"),
    ("seconds", lambda p: _table(Date=[int(t.timestamp()) for t in DAY]).to_csv(p, index=False), "seconds"),
    ("names", lambda p: _table().rename(columns={"Date": "trade_date", "Close": "PX_LAST"}).to_csv(p, index=False), "used as the price"),
    ("compact", lambda p: _table(Date=DAY.strftime("%Y%m%d")).to_csv(p, index=False), None),
    ("reversed", lambda p: _table()[::-1].to_csv(p, index=False), None),
    ("utf16", lambda p: _table().to_csv(p, sep="\t", index=False, encoding="utf-16"), "separated"),
])
def test_usual_ways_to_write_a_table(tmp_path, name, make, word):
    p = tmp_path / f"{name}.csv"
    make(p)
    notes = _same(p)
    assert (word is None and not notes) or any(word in n for n in notes)


def test_broken_prices_are_left_out_and_splits_are_named():
    v = PX.copy()
    v[100], v[200], v[300] = 0.0, -5.0, v[300] * 100
    v[400:] /= 10
    f, meta = prepare_frame(_table(Close=v), days=None)
    c, t = f["close"].to_numpy(), " | ".join(meta["notes"])
    assert np.isnan(c[[100, 200, 300]]).all() or len(f) == N - 3
    assert "zero or negative" in t and "single broken price" in t and "10 to 1, maybe a split" in t
    x = PX.copy()
    x[500:] *= 0.6                                                         # a crash of 40% is news, not a fault
    assert prepare_frame(_table(Close=x), days=None)[1]["notes"] == []


def test_doubtful_dates_and_unreadable_cells():
    d = [f"{m:02d}/{q:02d}/2020" for m in range(1, 13) for q in range(1, 13)]
    assert any("month first" in n for n in tidy(pd.DataFrame({"date": d, "close": np.arange(1.0, 145.0)})).attrs["notes"])
    with pytest.raises(ValueError, match="not readable as numbers"):
        tidy(_table(Close=["high"] * N))

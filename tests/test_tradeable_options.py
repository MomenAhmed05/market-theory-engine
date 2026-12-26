import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte


def test_tradeable_exact_respects_fill_open_and_per_bar_cost():
    """EXACT-* rules must honour fill='open', per-bar cost_bp, force_offset, and interval='t'."""
    n = 420
    ts = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    is_mon = np.asarray(ts.dayofweek == 0, dtype=bool)
    gap = np.where(is_mon, 0.01, 0.0)                                # +100 bp overnight gap into Monday open
    close = 100.0 * np.exp(np.cumsum(gap))
    open_p = close.copy()                                            # zero intraday move after open
    df = pd.DataFrame({"ts": ts, "open": open_p, "close": close})
    scan_end = ts[260]
    res = {
        "search_end": ts[170].isoformat(),
        "world_meta": {"days": 261, "end": scan_end.isoformat()},
        "accepted": [{
            "family": "EXACT-CLOCK",
            "sign": 1.0,
            "markets": ["market"],
            "program": {"zone": "UTC", "slot_bar": 0, "days": "Mon", "w_post": 1, "kernel": "PRICE+", "bar_minutes": 1440},
        }],
    }
    cost_vec = np.where(is_mon, 40.0, 0.0)
    hold = ts[261]

    r_close = mte.tradeable(df, res, cost_bp=cost_vec, days=1000, fill="close", interval="t", holdout_from=hold)[0]
    r_open = mte.tradeable(df, res, cost_bp=cost_vec, days=1000, fill="open", interval="t", holdout_from=hold)[0]
    r_off = mte.tradeable(df, res, cost_bp=0.0, days=1000, fill="close", force_offset=1, holdout_from=hold)[0]

    assert r_close["interval_method"] == "t" and r_close["cost_bp_kind"] == "per_bar"
    assert r_close["gross_bp"] == pytest.approx(100.0, abs=1.0)
    assert r_close["cost_bp_mean"] == pytest.approx(40.0, abs=1.0)
    assert r_close["net_bp"] == pytest.approx(60.0, abs=1.0)

    assert r_open["fill"] == "open" and r_open["interval_method"] == "t"
    assert abs(r_open["gross_bp"]) < 1.0                             # gap-only move earns ~0 bp at the open
    assert r_open["verdict"] != "TRADEABLE"

    assert r_off["forced_offset"] == 1
    assert abs(r_off["gross_bp"]) < 1.0                              # shifting entry +1 bar misses Monday's gap


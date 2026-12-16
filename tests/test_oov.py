import json
import pathlib

import numpy as np
import pandas as pd

import market_theory_engine as mte
from market_theory_engine._engine import family_oov


def _grid(n_days=4):
    n = n_days * 288
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(3)
    r = rng.normal(0, 0.001, n)
    return {
        "ts": ts, "r": r * 1e4, "f": rng.uniform(-1, 1, n), "oi": 1000.0 + np.cumsum(rng.normal(0, 1, n)),
        "close": 100 * np.exp(np.cumsum(r)), "volume": rng.uniform(10, 100, n),
        "tod": np.tile(np.arange(288), n_days), "dow": ts.dayofweek.to_numpy(),
    }


def test_features_shape_and_warmup():
    s = _grid(4)
    F, z, f = family_oov.features(s)
    assert len(F) == len(s["ts"]) and len(z) == len(F) and len(f) == len(F)
    assert F.iloc[: 2 * 288].isna().all().all()        # warm-up rows are NaN
    assert F.iloc[2 * 288:].notna().all().all()       # usable rows complete
    assert {"z0", "f0", "sz288", "lv0", "doi24", "rvr", "todc", "dow"} <= set(F.columns)


def test_episode_mask_after_trigger():
    tick = np.zeros(20, bool)
    tick[5] = True
    m = family_oov.episode_mask(tick, 3)
    assert np.flatnonzero(m).tolist() == [6, 7, 8]     # response bars t+1 .. t+w_post
    assert int(m.sum()) == 3


def test_gate_file_present_and_calibrated():
    p = pathlib.Path(mte.__file__).resolve().parent / "data" / "oov_gate.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert set(d["gate"]) == {"loc", "abs", "flow"}
    assert all(0.0 < v < 1.0 for v in d["gate"].values())
    assert d["n_controls"] == 36


def test_describe_oov():
    s = mte.describe({"family": "OOV", "program": {"feature": "sz6", "side": -1, "thr": -1.5, "q": 0.02,
                                                    "kernel": "FLOW", "w_post": 6, "sign": 1}})
    assert "FLOW" in s and "sz6" in s and "6 bars" in s


def test_oov_is_opt_in():
    from market_theory_engine import api
    assert api._ENGINE_CONFIG["oov"] is False


def test_v12_gate_pool_and_columns():
    p = pathlib.Path(mte.__file__).resolve().parent / "data" / "oov_gate_v12.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["version"] == "1.2" and d["k"] == 25 and d["alpha"] == 0.05
    assert set(d["counts"]) == {"BOOVs", "BOOVr", "A03"}           # three background generators
    assert len(d["pool"]) == sum(d["counts"].values()) >= 300
    gm = family_oov.matched_gate()
    assert set(gm["cols"]) == {(s, h) for s in ("rho", "T") for h in ("loc", "abs", "flow")}


def test_v12_threshold_follows_background():
    """The same statistic needs more to pass on a background that is itself more predictable."""
    gm = family_oov.matched_gate()
    col = gm["cols"][("rho", "flow")]
    pool = json.loads((pathlib.Path(mte.__file__).resolve().parent / "data" / "oov_gate_v12.json").read_text())["pool"]
    X = np.array([[w["bg"][f] for f in family_oov.HEAD_FEAT["flow"]] for w in pool])
    lo, hi = X[np.argmin(X[:, 0])], X[np.argmax(X[:, 0])]          # least / most persistent flow in the pool
    assert col(hi)[0] > col(lo)[0]


def test_v12_abstains_outside_span():
    gm = family_oov.matched_gate()
    far = np.full(len(family_oov.HEAD_FEAT["abs"]), 50.0)           # nothing like any pool background
    thr, inspan = gm["cols"][("rho", "abs")](far)
    assert inspan is False


def test_background_stats_keys_cover_head_features():
    s = _grid(4)
    bg = family_oov.background_stats(s)
    assert set(sum(family_oov.HEAD_FEAT.values(), [])) <= set(bg)
    assert all(np.isfinite(v) for v in bg.values())


def test_fixed_mode_keeps_v11_gate():
    thr = family_oov.gate_thresholds(None)
    assert set(thr) == {"loc", "abs", "flow"}                     # v1.1 thresholds still shipped for oov_gate_mode="fixed"


def test_oov_abstains_on_non_5_minute_bars():
    s = _grid(4)
    s["bar_steps"] = 12                                   # hourly bars on the 5-minute grid
    rec = family_oov.oov_family(s, None, {})
    assert rec["accepted_list"] == [] and all(h["abstained"] == ["bar_size"] for h in rec["heads"].values())

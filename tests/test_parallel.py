"""Several cores and stored fits must never change a result, not even in the last bit."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from market_theory_engine import api
from market_theory_engine.baseline import ladder
from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import nulls, pipeline
from market_theory_engine.parallel import cores, n_cores, one_blas_thread, run_all
from market_theory_engine.stream import build_stream


def _bars(days=60, freq="5min", seed=0, flow=True):
    g = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01", periods=int(days * pd.Timedelta("1D") / pd.Timedelta(freq)), freq=freq, tz="UTC")
    r = g.standard_t(4, len(ts)) * 5e-4 * (1 + 0.5 * np.sin(np.arange(len(ts)) / 300))
    d = pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r)), "volume": g.lognormal(3, 1, len(ts))})
    if flow:
        d["taker_buy_volume"] = d["volume"] * g.uniform(0.3, 0.7, len(ts))
    return d


def test_forecast_is_the_same_on_several_cores():
    for freq, days, h in (("5min", 60, (1, 12)), ("1h", 300, (4,))):
        d = _bars(days, freq)
        one = api.forecast(d, days=None, horizons=h)
        many = api.forecast(d, days=None, horizons=h, n_jobs=3)
        pd.testing.assert_frame_equal(one, many, check_exact=True)


def test_exact_search_is_the_same_on_several_cores():
    d = _bars(120)
    a, b = (api.scan(d, days=None, config=EngineConfig(exact=True, n_jobs=n)) for n in (1, 3))
    assert a["accepted"] == b["accepted"]
    assert a["S2_confirm"] == b["S2_confirm"]


def test_second_fit_takes_over_solved_blocks_only_for_equal_data():
    s = build_stream(_bars(120), days=None)
    ts = pd.DatetimeIndex(s.ts)
    first = pipeline.slice_stream(s, end_ts=ts[ts.size * 2 // 3])
    cfg, keep = EngineConfig(bstar_members=("B1MT", "B2C")), {}
    ladder.ladder(first, cfg=cfg, causal_return=True, keep=keep)
    for spec in ("B1MT@NY", "B2C@UTC"):
        store = ladder.carry_over(keep["r"], s, "r", spec)
        assert store["fits"][("r", spec)]
        a, _ = ladder.fit_member(s, "r", spec, cfg, cache=store, causal_return=True)
        b, _ = ladder.fit_member(s, "r", spec, cfg, causal_return=True)
        assert all(np.asarray(a[k]).tobytes() == np.asarray(b[k]).tobytes() for k in a if isinstance(a[k], np.ndarray))
    d = _bars(120)
    d.loc[2000, "close"] *= 1.001
    assert not ladder.carry_over(keep["r"], build_stream(d, days=None), "r", "B1MT@NY").get("fits")


def test_copies_drawn_ahead_stop_at_the_same_place():
    x = np.random.default_rng(0).normal(size=200)          # exactly as many copies as planned: one more is an error

    def draw(j):
        return {"A": float(x[j])}

    for obs in (0.1, 1.5, 9.0):
        a = nulls.run_sequential({"A": obs}, draw, 0.05, n=200)
        with cores(4):
            b = nulls.run_sequential({"A": obs}, draw, 0.05, n=200)
        assert a[0]["A"].tolist() == b[0]["A"].tolist() and a[1:] == b[1:]


def test_limits_are_given_back():
    before = [i["num_threads"] for i in threadpool_info()]
    with one_blas_thread(), one_blas_thread():
        assert all(i["num_threads"] == 1 for i in threadpool_info() if i["user_api"] == "blas")
    assert [i["num_threads"] for i in threadpool_info()] == before
    with cores(3):
        assert run_all([n_cores] * 3) == [1, 1, 1]          # the pieces start no more threads
    assert n_cores() == 1


def test_random_copies_keep_their_number_on_many_cores():
    import time

    import numpy as np

    from market_theory_engine.discovery import nulls
    from market_theory_engine.parallel import cores

    def values(n):
        rng = np.random.default_rng(3)
        turn = nulls.InOrder(lambda: int(rng.integers(0, 1000)))

        def draw(j):
            time.sleep(0.003 * (3 - j % 4))                       # the first copy of each group asks last
            return {"A": float(turn(j))}

        with cores(n):
            return nulls.run_sequential({"A": 999.5}, draw, 0.05)[0]["A"]

    assert np.array_equal(values(1), values(4))


def test_no_search_depends_on_the_start_of_the_program():
    import pathlib

    import market_theory_engine as m

    for f in pathlib.Path(m.__file__).parent.rglob("*.py"):
        assert " hash(" not in f.read_text(encoding="utf-8"), f"{f.name}: hash() of a text changes with every start"

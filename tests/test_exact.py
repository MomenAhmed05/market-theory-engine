"""The exact search on one market: planted rules are found, noise stays silent, and only the past is used."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import api, check, cli
from market_theory_engine.config import EngineConfig
from market_theory_engine.discovery import exact, exact_more, exact_run
from market_theory_engine.stream import build_stream

BASE = dict(bstar_members=("B1MT",), bstar_zones=("UTC",), families=("CLOCK-LOC",))
CFG = EngineConfig(exact_targets=("PRICE",), exact_flips=300, **BASE)
DAYS = 150


def _five_minutes(days: int = DAYS, seed: int = 3, plant: bool = True) -> pd.DataFrame:
    """Planted: after a large fall, a small rise for 12 bars."""
    rng = np.random.default_rng(seed)
    n = days * 288
    r = rng.standard_t(5, n) * 8
    t = 300
    while plant and t < n - 13:
        if r[t - 1] < -27:
            r[t : t + 12] += 3.0
            t += 12
        else:
            t += 1
    return pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"), "close": 100 * np.exp(np.cumsum(r) / 1e4), "volume": 1.0})


def _daily(n: int, kind: str, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    d = pd.bdate_range("2004-01-01", periods=n, tz="UTC")
    x = 90 * r.standard_t(5, n)
    if kind == "monday":
        x += np.where(d.dayofweek == 0, 60, -15)
    if kind == "month":
        x += np.where(d.day <= 3, 75, 0)
    if kind == "reversal":
        for t in range(1, n):
            x[t] -= 0.4 * x[t - 1]
    return pd.DataFrame({"ts": d, "close": 100 * np.exp(np.cumsum(x) / 1e4)})


def _panel(z: np.ndarray, bpd: int = 1, flow=None) -> exact.Panel:
    T = len(z)
    ix = pd.bdate_range("2010-01-04", periods=T, tz="UTC") if bpd == 1 else pd.date_range("2010-01-04", periods=T, freq=f"{1440 // bpd}min", tz="UTC")
    sec = ix.as_unit("s").asi8.astype(np.int64)
    z, nu = z.reshape(-1, 1), np.full((T, 1), 6.0, np.float32)
    f = None if flow is None else flow.reshape(-1, 1).astype(np.float32)
    return exact.Panel(names=["market"], t0=int(sec[0]), step_sec=86_400 // bpd, bpd=bpd, Z=z.astype(np.float32), NU=nu, F=f,
                       NUF=None if f is None else nu, r=(z * 100).astype(np.float32), sig=np.full((T, 1), 100.0, np.float32), ts_sec=sec)


def _exact(res: dict) -> list[dict]:
    return [a for a in res["accepted"] if a["family"].startswith("EXACT")]


@pytest.fixture(scope="module")
def scanned():
    df = _five_minutes()
    return df, api.scan(df, days=DAYS, config=CFG, exact=True)


def test_finds_a_planted_state_rule_and_is_json(scanned):
    _, res = scanned
    json.dumps(res)
    hit = [a for a in _exact(res) if a["family"] == "EXACT-STATE" and a["program"]["kernel"] == "PRICE+" and a["program"]["side"] == "lower"]
    assert hit, res["finding"]
    assert hit[0]["p"] < 0.01 and hit[0]["economics"]["confirm"]["bp_per_trade"] > 0
    assert "EXACT" not in api.describe(hit[0]) and "price rises" in check.plain(hit[0])


def test_date_and_cost_test_of_exact_rules(scanned):
    df, res = scanned
    d = api.date(df, findings=res, days=DAYS, config=CFG, n_perm=99)
    assert len(d) == len(res["accepted"])
    same = mte.tradeable(df, res, cost_bp=0.0)
    assert all(x["verdict"] in ("NOT ASSESSED", None) for x in same) and any("same_window" in x for x in same)
    with pytest.raises(ValueError):
        mte.tradeable(df, res, cost_bp=0.0, holdout_from="2024-02-01")
    full, k = _five_minutes(DAYS + 40), next(i for i, a in enumerate(res["accepted"]) if a["family"] == "EXACT-STATE")
    new = pd.Timestamp("2024-01-01") + pd.Timedelta(days=DAYS)
    x, y = (mte.tradeable(full, res, cost_bp=c, days=DAYS + 40, holdout_from=new)[k] for c in (0.0, 80.0))
    assert x["gross_bp"] > 0 and x["net_bp_one_bar_later"] is not None
    assert y["verdict"] == "NOT TRADEABLE" and np.isclose(y["net_bp"], x["net_bp"] - 80)


def test_exact_only_adds_to_the_normal_search():
    df = _five_minutes(100, seed=5)
    base = EngineConfig(**BASE)
    a = api.scan(df, days=100, config=base)
    b = api.scan(df, days=100, config=base, exact=True)
    assert not any(k.startswith("EXACT") for k in a["families"]) and any(k.startswith("EXACT") for k in b["families"])
    assert [x for x in b["accepted"] if not x["family"].startswith("EXACT")] == a["accepted"]
    json.dumps(b)


def test_states_use_the_past_only():
    P = exact_run.level_panel(build_stream(_five_minutes(120, seed=9), days=120), CFG)
    cut = 100 * 288
    Q = exact.Panel(**{**P.__dict__, "Z": P.Z.copy()})
    Q.Z[cut:] = -Q.Z[cut:] * 3
    for nm in exact.state_names(P):
        a, b = exact.state_value(P, nm), exact.state_value(Q, nm)
        assert np.array_equal(a[: cut + 1], b[: cut + 1], equal_nan=True), nm
        qs, k = np.array([0.01, 0.99]), cut // (5 * 288)
        assert np.array_equal(exact.past_quantiles(P, a, qs)[: k + 1], exact.past_quantiles(Q, b, qs)[: k + 1], equal_nan=True)


def test_events_use_the_past_only():
    g = np.random.default_rng(3)
    T, bpd = 24 * 260, 24
    z, f = g.standard_normal(T), g.standard_normal(T)
    cut = 24 * 200
    z2, f2 = z.copy(), f.copy()
    z2[cut:], f2[cut:] = -2 * z2[cut:], -2 * f2[cut:]                    # another future
    a, b = (exact.ExactScanner(_panel(x, bpd, y), CFG) for x, y in ((z, f), (z2, f2)))
    rules = [("EXACT-DRIVE", {"zone": "NY", "w_post": 2, "drive": d, "days": "Wkday", "slot_bar": 10}) for d in a._drive_menu()]
    rules += [("EXACT-DRIVE", {"zone": "UTC", "w_post": 2, "drive": "RET24!", "period_bars": 7, "days": "all", "slot_bar": 3})]
    rules += [("EXACT-SIGNED", p) for p in a._signed_menu()]
    for fam, p in rules:
        out = []
        for sc in (a, b):
            t, i, e = sc.events_of(exact._Rule(fam, dict(p), "PRICE", 1.0, 0.0, 1.0))
            k = t <= cut                                                    # an entry at bar ``cut`` may use bars before it only
            out.append(np.stack([t[k], i[k], e[k]]))
        np.testing.assert_allclose(out[0], out[1], err_msg=f"{fam} {p}")


def test_silent_on_noise():
    got = [exact.ExactScanner(_panel(np.random.default_rng(s).standard_normal(1500)), CFG).run()["accepted"] for s in range(20, 44)]
    assert sum(bool(x) for x in got) <= 1


def test_flip_test_is_uniform_under_the_null():
    rng = np.random.default_rng(0)
    p = [exact._flip_p(rng.standard_t(4, 60) * rng.gamma(1, 1, 60), 500, s)[1] for s in range(400)]
    assert 0.02 < np.mean(np.array(p) <= 0.05) < 0.085


def test_error_budget_is_paid_once():
    """Expected false claims over all candidates of all searches stay inside the budget, and no second penalty is taken."""
    cfg, NS = EngineConfig(), SimpleNamespace
    u = -np.log1p(-min(cfg.exact_search_alpha, cfg.exact_search_p))      # weaker candidates never reach the check
    for K in (6, 20, 44):
        f = NS(cfg=cfg, P=NS(S=1), info={"searches": K}, _loose=lambda: cfg.exact_search_alpha)
        g = np.random.default_rng(K)
        tot, n = 0.0, 20_000
        for _ in range(n):                    # each search without an effect: the number of candidates below u is Poisson
            m = g.poisson(u * K)
            p = -np.expm1(-g.uniform(0, u, m))
            tot += exact.ExactScanner.levels(f, [NS(p=float(x)) for x in p]).sum() if m else 0.0
        most = min(cfg.exact_alpha, K * cfg.exact_search_p * cfg.exact_confirm_cap)      # few searches cannot use the whole budget
        assert 0.7 * most < tot / n < 1.15 * cfg.exact_alpha
        one, many = (exact.ExactScanner.levels(f, [NS(p=0.002)] * k)[0] for k in (1, 9))
        assert one == many


def test_special_days_are_compared_with_the_same_clock_time():
    """A busy market open is busy on every weekday, so it must not look like an effect of the date."""
    g = np.random.default_rng(3)
    week = np.arange(300) % 7 < 5
    M = g.normal(size=(300, 4)) + np.where(week[:, None], 3.0, -1.0)
    special = week & (np.arange(300) % 11 == 0)
    M[special, 2] += 2.0
    R = exact._against_same_slot(M, week)
    t = R[special].mean(0) / (R[special].std(0) / np.sqrt(special.sum()))
    assert abs(t[[0, 1, 3]]).max() < 3.0 and t[2] > 5.0


def test_fair_score():
    n = np.array([30, 3000])
    assert exact._fair(np.array([5.4, 5.4], np.float32), n)[0] > 9        # near the limit of sqrt(30): almost always right
    assert abs(exact._fair(np.array([5.4, 5.4], np.float32), n)[1] - 5.4) < 0.05
    g = np.random.default_rng(0).standard_normal((200_000, 12))
    x = exact._fair((g.sum(1) / np.sqrt((g**2).sum(1))).astype(np.float32), 12)
    assert abs((np.abs(x) > 2.576).mean() - 0.01) < 0.002                    # the scale of a normal score


def test_daily_bars_use_all_history_and_find_the_weekday():
    f = _daily(2400, "monday", 5)
    R = api.scan(f)
    assert R["n_bars"] > 1500                                               # two thirds of all history, not of two years
    days = [c for c in R["accepted"] if c["program"].get("days") == "Mon"]
    assert days and "WARNING" not in check.verdicts(R)[0]["pattern"]
    z = R["smallest_visible"]
    assert abs(z["days"] - len(f)) < 5
    assert 85 < z["normal_day_bp"] < 125 and 30 < z["one_weekday_bp"] < 60 and z["every_second_day_bp"] < z["one_weekday_bp"]
    assert api.scan(f, days=730)["n_bars"] < 500                            # a window that the user names is kept
    assert not any(api.scan(_daily(2400, "none", 50 + s))["accepted"] for s in range(6))


def test_daily_bars_find_a_monthly_habit_and_a_reversal():
    R = api.scan(_daily(5000, "month", 2))
    assert _exact(R) and all("minute" not in check.plain(x) for x in R["accepted"])       # daily bars are described in days
    for s in range(3):                                                      # strong enough that the forecast model learns it too
        assert any("RET" in str(c["program"]) or "MOVE" in str(c["program"]) for c in api.scan(_daily(5000, "reversal", s))["accepted"])


def test_short_daily_file_does_not_crash():
    assert api.scan(_daily(150, "none", 3), days=None)["finding"] == "nothing found"


def test_more_than_one_market_gives_one_sentence(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    f = _daily(300, "none", 1)
    for k in "ab":
        f.to_csv(f"{k}.csv", index=False)
    for cmd in ("check", "scan", "date"):
        assert cli.main([cmd, "a.csv", "b.csv"]) == 2
        err = capsys.readouterr().err.strip()
        assert "needs one market, not 2" in err and "\n" not in err
    with pytest.raises(ValueError, match="needs one table"):
        api.scan({"A": f, "B": f})


def test_plain_words():
    p = {"zone": "NY", "w_post": 12, "drive": "FLOW_NewYork", "days": "Wkday", "slot_bar": 114, "slot": "09:30", "kernel": "PRICE-"}
    s = check.plain({"family": "EXACT-DRIVE", "program": p, "markets": ["market"]})
    assert s.startswith("On weekdays at 09:30 New York time: price moves against its order flow in the last New York session")
    assert set(exact_more.FAMILIES) <= set(EngineConfig().exact_families)


def test_own_event_days_of_daily_bars_keep_their_dates():
    """Daily tables have no weekend rows: a marked day must stay on its own row (it used to move and to drop out)."""
    from market_theory_engine.discovery import exact
    from market_theory_engine.stream import build_stream

    marks = [100, 300, 600, 1000, 1200]
    rng = np.random.default_rng(0)
    n = 1305
    flag = np.zeros(n)
    flag[marks] = 1.0
    day = pd.DataFrame({"time": pd.bdate_range("2020-01-01", periods=n), "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), "caldays": flag})
    s = build_stream(day, days=None)
    none = {"z": np.zeros(s.ts_sec.size), "nu": np.full(s.ts_sec.size, 5.0), "sig": np.ones(s.ts_sec.size)}
    P = exact.build_panel({"m": s}, {"m": {"r": none, "f": none}})
    assert np.flatnonzero(P.caldays).tolist() == marks


def test_cycles_never_copy_the_time_of_day():
    """64 bars of 5 minutes meet only nine times of day: normal daily volatility then looks like a cycle."""
    import math

    from market_theory_engine.discovery.families import DAY, PERIODS

    assert 64 not in PERIODS and min(DAY // math.gcd(DAY, p) for p in PERIODS) > 12
    assert {60, 84, 132, 156, 204, 372, 444} <= set(PERIODS)

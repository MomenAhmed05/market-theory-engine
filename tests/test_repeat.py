"""Repeated checks of the same data: the list on this computer, the stricter limit, and the tries with own columns."""
import json

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import EngineConfig, check, repeat, view


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    f = tmp_path / "checks.jsonl"
    monkeypatch.setenv("MTE_CHECKS", str(f))
    return f


def _prices(n=900, seed=0):
    g = np.random.default_rng(seed)
    t = pd.bdate_range("2015-01-01", periods=n, tz="UTC").as_unit("s").asi8
    return t, 100 * np.exp(np.cumsum(g.normal(0, 0.01, n)))


def test_only_new_days_new_settings_or_a_new_start_count(ledger):
    t, c = _prices()
    run = lambda n, cost=5, start="2017-01-01": repeat.count({"market": (t[:n], c[:n])}, {"cost_bp": cost}, start)
    assert [run(600)["checks"], run(600)["checks"], run(620)["checks"], run(620, 6)["checks"], run(620, 6, "2017-02-01")["checks"]] == [1, 1, 2, 3, 4]
    assert run(620)["starts"] == ["2017-01-01", "2017-02-01"]
    assert repeat.count({"market": _prices(seed=5)}, {})["checks"] == 1                                        # other data
    text = ledger.read_text()
    assert "market" not in text and all(set(json.loads(x)) <= {"h", "d", "a", "b", "end", "set", "at", "from", "plan"} for x in text.splitlines())


def test_a_broken_list_or_the_switch_does_not_stop_the_check(ledger, monkeypatch):
    ledger.write_text('{"h": [1], half a line\n[]\n')
    t, c = _prices()
    assert repeat.count({"market": (t, c)}, {})["checks"] == 1
    monkeypatch.setenv("MTE_CHECKS", "off")
    assert repeat.count({"market": (t, c)}, {}) is None and repeat.searched({"market": (t, c)}, {"x_a": {"market": (t, c)}}) is None


def test_the_limit_falls_with_time_and_ends_with_the_plan():
    need = [repeat.strict(1.0, 0.1, 1.9, y, 4.0)["needed"] for y in (0.25, 1.0, 4.0)]
    assert need == pytest.approx([2.2284 * 4, 2.2284 * 2, 2.2284])
    assert repeat.strict(1.0, 0.5, 1.5, 3.9, 4.0)["passes"] and not repeat.strict(1.0, 0.5, 1.5, 4.1, 4.0)["passes"]


def test_wrong_yes_with_monthly_checks_stays_small():
    """A rule without profit after costs, checked each month for three years from one first day."""
    W, D, M = 2000, 252, 21
    x = np.random.default_rng(3).standard_t(5, (W, 3 * D)) / np.sqrt(5 / 3)
    plain, plan = np.zeros(W, bool), np.zeros(W, bool)
    for e in range(3 * M, 3 * D + 1, M):
        m, se = x[:, :e].mean(1), x[:, :e].std(1, ddof=1) / np.sqrt(e)
        plain |= m > 1.96 * se
        plan |= [repeat.strict(a, a - 1.96 * b, a + 1.96 * b, e / D, 3.0)["passes"] for a, b in zip(m, se)]
    assert plain.mean() > 0.08 and plan.mean() < 0.035


def test_check_shows_the_history_and_only_the_plan_changes_the_verdict(ledger, tmp_path):
    g = np.random.default_rng(1)
    ts = pd.date_range("2024-01-01", periods=288 * 150, freq="5min", tz="UTC")
    r = g.normal(0, 8e-4, ts.size)
    at = np.asarray((ts.hour == 14) & (ts.minute < 15))
    r[at] += 8e-4
    d = pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r)), "volume": 1.0})

    def run(n, **k):
        d.iloc[: 288 * n].to_parquet(tmp_path / "coin.parquet")
        return check.check(str(tmp_path / "coin.parquet"), out=str(tmp_path / "out"), card=False, cost_bp=2.0, holdout_days=40, days=n, **k)

    a, b = run(140), run(150)
    assert a["tradeable"][0]["verdict"] == "TRADEABLE" and "times since" not in a["summary"]
    assert "2 times since" in b["summary"] and "Keep the first day" in b["summary"]
    p = run(150, plan_years=3)
    assert p["tradeable"][0]["verdict"] == "UNDETERMINED" and "of 3: best score" in p["summary"]
    assert p["tradeable"][0]["interval_bp"] == b["tradeable"][0]["interval_bp"]


def test_the_plan_needs_a_holdout():
    with pytest.raises(ValueError, match="plan_years"):
        check.check(pd.DataFrame(), cost_bp=1.0, plan_years=2)


def test_a_rule_on_an_own_column_must_be_rarer_after_other_columns(ledger):
    g = np.random.default_rng(1)
    n, x = 2500, np.random.default_rng(2).normal(size=2500)
    c = 100 * np.exp(np.cumsum(0.01 * (np.r_[0, 0.45 * x[:-1]] + g.normal(size=n))))
    d = pd.DataFrame({"ts": pd.bdate_range("2012-01-01", periods=n, tz="UTC"), "close": c, "x_own": x})
    first = mte.scan(d, days=None)
    assert first["accepted"] and not any("tries" in q for q in first["accepted"])
    assert not any("tries" in q for q in mte.scan(d.rename(columns={"x_own": "x_new_name"}), days=None)["accepted"])       # the same column
    for j in range(2):
        mte.scan(d.assign(x_own=np.random.default_rng(10 + j).normal(size=n)), days=None)
    again = mte.scan(d.assign(x_two=np.random.default_rng(20).normal(size=n)), days=None)
    assert [q["tries"] for q in again["accepted"]] == [4] * len(again["accepted"])
    assert "search number 4" in "\n".join(view.patterns(again))
    many = mte.scan(d, days=None, config=EngineConfig(own_tries=100_000))
    assert [q["program"] for q in many["accepted"]] == [q["program"] for q in first["accepted"]]
    assert "none confirmed" in "\n".join(view.patterns(many)) and "NOT confirmed" in "\n".join(view.patterns(many))

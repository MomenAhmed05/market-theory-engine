"""The whole system as one: load -> scan -> date -> cost test -> report -> card, through the one command users run."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from market_theory_engine import check


def _write(folder: pathlib.Path, days: int, freq: str, extras: bool, seed: int = 0) -> str:
    """One market with a planted edge: after a strong last day the price falls back."""
    rng = np.random.default_rng(seed)
    bpd = 24 if freq == "h" else 1
    ts = pd.date_range("2016-01-03", periods=days * bpd, freq=freq, tz="UTC")
    r = rng.standard_t(5, ts.size) * 30
    c = np.zeros(ts.size + 1)
    for t in range(ts.size):
        if t > bpd:
            m = c[t] - c[t - bpd]
            r[t] -= (14 if bpd == 24 else 25) * np.sign(m) * (abs(m) > 40 * bpd**0.5)
        c[t + 1] = c[t] + r[t]
    d = pd.DataFrame({"ts": ts, "close": 100 * np.exp(c[1:] / 1e4), "volume": 1000.0 + rng.exponential(500, ts.size)})
    if extras:
        d["x_prem"] = rng.normal(0, 3, ts.size)
    f = folder / "market.csv"
    d.to_csv(f, index=False)
    return str(f)


@pytest.mark.parametrize("days,freq,extras", [(400, "h", False), (400, "h", True), (2500, "D", False)])
def test_one_command_runs_every_stage(tmp_path, days, freq, extras):
    src = _write(tmp_path, days, freq, extras)
    rec = check.check(src, out=str(tmp_path / "out"), cost_bp=1.0, holdout_days=100, run_date=True, report=True, card=True)
    p = {k: pathlib.Path(v) for k, v in rec["paths"].items()}
    assert all(v.exists() and v.stat().st_size > 0 for v in p.values()) and {"result", "findings", "card", "report_md", "report_html"} <= set(p)
    assert rec["holdout"]["days"] == 100 and rec["summary"].startswith("mte ")
    json.loads(p["result"].read_text(encoding="utf-8"))
    assert rec["verdicts"], "the planted edge is found"
    assert "book" not in rec and "book" not in rec["summary"]

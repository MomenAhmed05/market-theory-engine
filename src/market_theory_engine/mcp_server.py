"""Market Theory Engine v1.4 MCP server (6 tools).

Tools:
  mte_check(symbol, start, end, market, cost_bp, holdout_days)
  mte_check_file(path, days, cost_bp, holdout_days)
  mte_forecast(path, days)
  mte_date_file(path, days, segment_selective)
  mte_panel_file(path, max_days, hours_per_day, already_standardized)
  mte_scorecard()
"""
from __future__ import annotations

import contextlib
import functools
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

from . import api, check, view
from .tradeable import tradeable as tradeable_column

SCORECARD = """Market Theory Engine 1.5 - published benchmark scorecard (every loss included; forecasts use the past only)
Discovery:
- Hidden patterns in one market, closed exam: 73/120 with all new questions, 1.3 55/120; claims that match nothing 44 of 262 (1.3: 24 of 136), after folding echoes 27 of 158; empty worlds with a claim 0/40 (1.3: 0). Practice worlds: 27/66, 1.3 18/66, LASSO 7/66.
- False claims on noise: default 0/1,000 new worlds; all new questions 0/1,000 (before the cycle repair 6 and 7); opt-in --oov 15/500.
- Dating: one market 43/72 within 10 days (PELT 16/72, BOCPD 0/72), 1/36 false alarms (PELT 2/36); before the repair 37/72 and 5/36, same worlds.
- Unknown patterns (--oov): 51/116, 0/51 wrong; failed its written check (3 of 12 real-crypto controls, allowed 2); LightGBM 70/117 but claims in 383/500 noise worlds.
- Known releases: US employment 4/5 markets without a calendar, FOMC 4/5 with one, retail sales 0/5.
- Hidden forced seller (1,200 panels): 9% false calls on ordinary price changes (4% in a larger test with four strengths), power 0.73; chi-square and LSTM 100% false calls, but more power (0.93) and faster (6 against 18 hours).
Forecasting (new models at all bar sizes; GARCH-t and HAR rivals repaired since the 1.3.0 benchmarks):
- 5-minute bars, 15 markets, 72 market-years: density best in 72/72, volatility 68/72, event bars 27/72 (LightGBM 44).
- 15 minutes 72/72, 60 minutes 72/72 (1.3 67), 240 minutes 65/67 (1.3 56); lead proven on 15 of 15 markets at each size (1.3 at 240 minutes: 7).
- Daily bars, new model: best in 33/57 market-years (1.3 10), proven on 7 of 14 markets; better than 1.3 on 118 of 124 other markets; behind LightGBM on government bonds.
- Hourly US stocks: proven ahead of Kronos, LSTM and TCN on 40/40, of TimesFM on 10/10, of GARCH-t, HAR, LightGBM and XGBoost on 39/39; best in 424/427 stock-years (1.3 386); event bars 203/395.
- After scheduled releases: CRPS 11.69 bp, level with GARCH + events (11.61); 90% interval covers 88.4%. The interval recipe is part of the test script, not of forecast(); GARCH with the same recipe is level (11.73, 89.8%).
- Synthetic worlds (128): first in 4/4 regimes. Generator: first of 6 models, rank 2.42, but a block bootstrap is better and the test stocks were used before; one-step prediction trails GARCH-t.
- Value at risk (1% limit, strict test): passes on 0 of 15 markets at 5 and 15 minutes, 3 at 60, 10 at 240; GARCH-t: 1, 1, 4 and 8.
Meaning of a pass: unlikely to be chance in that window and held on the unseen last third; research software, not investment advice."""


def _tool(f):
    """Wrong input gives the reader one sentence, not a Python error."""
    @functools.wraps(f)
    def g(*args, **kw):
        try:
            return f(*args, **kw)
        except (ValueError, OSError) as e:
            return f"{f.__name__}: {e}"
    return g


def _run(
    data,
    name: str,
    days: int,
    cost_bp: float | None = None,
    holdout_days: int | None = None,
) -> str:
    if holdout_days is not None and cost_bp is None:
        return "holdout_days needs cost_bp: pass cost_bp as well."
    if cost_bp is not None and not float(cost_bp) >= 0:
        return "cost_bp must be 0 or more"
    scan_data, scan_days, holdout, holdout_from = data, int(days), None, None
    with contextlib.redirect_stdout(sys.stderr):
        if holdout_days is not None:
            holdout_n = int(holdout_days)
            if holdout_n < 1:
                return "holdout_days must be 1 or more"
            frame_full, _ = api.prepare(data, days=int(days))
            ts_full = pd.DatetimeIndex(frame_full["ts"])
            ts_full = ts_full.tz_convert("UTC") if ts_full.tz is not None else ts_full.tz_localize("UTC")
            holdout_from = pd.Timestamp(ts_full.max()).normalize() - pd.Timedelta(days=holdout_n - 1)
            in_scan = np.asarray(ts_full < holdout_from)
            scan_data = frame_full.loc[in_scan].reset_index(drop=True)
            scan_days = int(days) - holdout_n
            scan_days_actual = int(pd.DatetimeIndex(ts_full[in_scan]).normalize().nunique())
            if scan_days < api.MIN_DAYS or scan_days_actual < api.MIN_DAYS:
                return f"a holdout of {holdout_n} days leaves {scan_days_actual} days for the search; at least {api.MIN_DAYS} are needed"
            holdout = {
                "days": holdout_n,
                "from": str(holdout_from),
                "to": str(ts_full.max()),
                "bars": int(np.sum(np.asarray(ts_full >= holdout_from))),
                "scan_days": scan_days_actual,
            }
        t0 = time.time()
        res = api.scan(scan_data, days=scan_days)
        t1 = time.time()
        fc = api.forecast(data, days=int(days))
        trade = None
        if cost_bp is not None:
            if holdout_from is not None:
                trade = tradeable_column(data, res, cost_bp=float(cost_bp), days=int(days), holdout_from=holdout_from)
            else:
                trade = tradeable_column(data, res, cost_bp=float(cost_bp), days=int(days))
    return check.summary(
        name, res, fc, {"scan": t1 - t0, "forecast": time.time() - t1},
        trade=trade, cost_bp=cost_bp, holdout=holdout,
    )


def _days(path: str, days: int | None) -> int:
    return int(days) if days is not None else int(api._window(path, api.DEFAULT_DAYS))


@_tool
def mte_check(
    symbol: str,
    start: str,
    end: str,
    market: str = "um",
    cost_bp: float | None = None,
    holdout_days: int | None = None,
) -> str:
    """Download public 5-minute Binance bars and run scan + forecast (plus optional holdout tradeability check)."""
    days = (check._utc(end) - check._utc(start)).days
    if not api.MIN_DAYS <= days <= api.DEFAULT_DAYS:
        return f"The window must be {api.MIN_DAYS} to {api.DEFAULT_DAYS} days long (got {days})."
    df = check.fetch_binance(symbol, start, end, market)
    return _run(df, f"{symbol.upper()} {market} {start} .. {end}", days, cost_bp=cost_bp, holdout_days=holdout_days)


@_tool
def mte_check_file(
    path: str,
    days: int | None = None,
    cost_bp: float | None = None,
    holdout_days: int | None = None,
) -> str:
    """Run scan + forecast (plus optional holdout tradeability check) on a local .parquet or .csv file.

    Without ``days``: the last two years, or all history for daily bars."""
    return _run(path, pathlib.Path(path).stem, _days(path, days), cost_bp=cost_bp, holdout_days=holdout_days)


@_tool
def mte_forecast(path: str, days: int | None = None) -> str:
    """Past-only Student-t density forecast summary for a local file."""
    with contextlib.redirect_stdout(sys.stderr):
        fc = api.forecast(path, days=_days(path, days))
    return "\n".join(view.head("forecast", pathlib.Path(path).stem, {}) + view.risk(fc)).replace("\n\n\n", "\n\n")


@_tool
def mte_date_file(path: str, days: int | None = None, segment_selective: bool = True) -> str:
    """Run scan + structural break dating (optionally segment-selective) on a local file."""
    with contextlib.redirect_stdout(sys.stderr):
        days = _days(path, days)
        res = api.scan(path, days=days)
        dates = api.date(path, findings=res, days=days, segment_selective=bool(segment_selective))
    return json.dumps({"accepted": len(res.get("accepted") or []), "dates": dates}, indent=1)


@_tool
def mte_panel_file(
    path: str,
    max_days: int = 5,
    hours_per_day: int = 6,
    already_standardized: bool = True,
    reversion_filter: bool = True,
) -> str:
    """Run hidden forced-unwind detection on a local .npy / .npz / .parquet / .csv panel file."""
    from .cli import _load_panel

    with contextlib.redirect_stdout(sys.stderr):
        arr = _load_panel(path)
        res = api.scan_panel(
            arr, max_days=int(max_days), hours_per_day=int(hours_per_day),
            already_standardized=bool(already_standardized),
            reversion_filter=bool(reversion_filter),
        )
    return json.dumps({"detected": res.get("detected"), "best": res.get("best")}, indent=1)


@_tool
def mte_scorecard() -> str:
    """Published benchmark scorecard for Market Theory Engine 1.5, including all losses."""
    return SCORECARD


TOOLS = (mte_check, mte_check_file, mte_forecast, mte_date_file, mte_panel_file, mte_scorecard)


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError as e:
            raise SystemExit('The MCP server needs the mcp package: pip install "market-theory-engine[mcp]"') from e
    app = Server("market-theory-engine")
    for f in TOOLS:
        app.tool()(f)
    return app


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()

"""Market Theory Engine v1.3 MCP server (6 tools).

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

SCORECARD = """Market Theory Engine 1.3.0 - published benchmark scorecard (every loss included; strictly causal forecasts)
Forecasting (past-only Student-t density & empirical-Bayes winsorized variance):
- Real 5-minute markets (15 markets, 72 market-years): Best density D 72/72 (15/15 95% CI > 0 vs LightGBM); Best volatility QLIKE F 69/72 (15/15 full markets; up from 30/72 in v1.2); event-bar E 26/72 (loses to LightGBM 44/72).
- Hourly US stocks (40 large caps, 435 stock-years): mean QLIKE 1.848 (down from 12.874); ahead of LSTM and TCN on 40/40 stocks; ahead of zero-shot TimesFM 2.5 on 10/10 stocks (D 10/10, E 10/10, F 9/10).
- Other bar sizes (15 markets each): on par at 15m (D 72/72, F 66/72), 60m (D 70/72, F 68/72), and 240m (D 62/67, F 59/67) with 15/15 CI > 0 on all three; daily bars lose overall (D 40/65, 10/15 CI > 0 vs all rivals, 13/15 vs LightGBM; loses full D on EURGBP/EURUSD).
- Return path after scheduled releases (284 test releases): CRPS 11.69 bp with 90% interval coverage 88.4% (up from 69.4% in v1.2, via adaptive conformal calibration).
- Fresh synthetic worlds (128 worlds across 4 regimes): Rank 1 in 4/4 families ahead of LightGBM and GARCH-t.
Discovery, dating, panels, and synthesis:
- Realistic-background noise (1,000 fresh worlds): 3/1,000 false claims (0.30%, 95% CI 0.10-0.88%; 10x lower than v1.2's 3.1%).
- Discovery on two-year synthetic worlds (72 worlds, 66 planted, 8 controls): 18/66 recalled vs LASSO 7/66 (123 false, 2/8 ctl) and Event Study 6/66; false accepts cut >3x vs v1.2 (3/49 = 6.1% vs 10/50 = 20.0%), 0/8 controls, state triggers 2/12 (up from 0/12; plus 10/72 recalled with 0/24 controls on two dedicated fresh state sets).
- Structural break dating (fresh two-year worlds, 3 independent sets): 15/24, 12/24, and 10/24 dated within 10 days (37/72 pooled: starts 24/36, stops 13/36), 5/36 control false breaks (up from 0/23 in v1.2).
- Out-of-vocabulary mechanisms (opt-in --oov, zero external pool, zero abstention): 51/116 recalled (44.0%), 0/51 wrong outputs (0.0%), 0/24 synthetic controls, 15/500 realistic noise (3.0%), 4/200 unseen generator (2.0%), 3/12 real-crypto controls (25.0%).
- Real-market scheduled releases & clocks (20 markets): auto-finds US employment report (first Friday 08:30 ET) on 4/5 macro markets with zero calendar (0/5 in v1.2); with calendar finds employment 4/5 and FOMC 4/5 with 0/15 shifted-date placebos (retail sales 0/5); London fix/open volatility priced within 2.3% (0.99-1.02); 4 recurring mechanisms across 3-4 markets (vs 1 in v1.2), 21/21 stable in both halves.
- Hidden forced seller (1,200 panels): cuts ordinary-repricing false calls from 19% to 8% at default specificity (null FA 2.3%, online detection 81% at 18h delay); at matched 19% repricing false calls reaches 84% power and 0% shock false calls.
- Synthetic market generator (20 tickers x 3 seeds): #1 composite rank 2.42, 95% CI > 0 vs all 5 rivals (predictive TSTR loss still trails GARCH-t and GJR-GARCH).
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
    days: int = 180,
    cost_bp: float | None = None,
    holdout_days: int | None = None,
) -> str:
    """Run scan + forecast (plus optional holdout tradeability check) on a local .parquet or .csv file."""
    return _run(path, pathlib.Path(path).stem, int(days), cost_bp=cost_bp, holdout_days=holdout_days)


@_tool
def mte_forecast(path: str, days: int = 180) -> str:
    """Past-only Student-t density forecast summary for a local file."""
    with contextlib.redirect_stdout(sys.stderr):
        fc = api.forecast(path, days=int(days))
    return "\n".join(view.head("forecast", pathlib.Path(path).stem, {}) + view.risk(fc))


@_tool
def mte_date_file(path: str, days: int = 180, segment_selective: bool = True) -> str:
    """Run scan + structural break dating (optionally segment-selective) on a local file."""
    with contextlib.redirect_stdout(sys.stderr):
        res = api.scan(path, days=int(days))
        dates = api.date(path, findings=res, days=int(days), segment_selective=bool(segment_selective))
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
    """Published benchmark scorecard for Market Theory Engine 1.3.0, including all losses."""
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

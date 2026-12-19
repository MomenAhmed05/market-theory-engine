"""Market Theory Engine as an MCP server, so an AI assistant or agent can make a pattern pass a fair test before it
acts on it.

    pip install "market-theory-engine[mcp]"
    claude mcp add mte -- mte-mcp                                   # Claude Code
    {"mcpServers": {"mte": {"command": "mte-mcp"}}}                 # Claude Desktop, Cursor and other MCP clients

Tools
  mte_check(symbol, start, end, market)  public 5-minute bars (Binance archive) -> scan + forecast -> verdicts
  mte_check_file(path, days)             the same on a local .parquet / .csv file (ts, close[, flow, volume])
  mte_forecast(path, days)               past-only return-distribution forecast summary for a local file
  mte_scorecard()                        what the engine has and has not shown (published numbers, with the losses)

A scan takes minutes on a laptop (longer when a pattern passes).
"""
from __future__ import annotations

import contextlib
import pathlib
import sys
import time

from . import api, check

SCORECARD = """Market Theory Engine - published scorecard (15 comparisons fixed in advance; run by the author on engine
1.2.2; later 1.2.x releases add tools around the same engine code).
Shown: no pattern claimed on 500 pure-noise datasets (95% upper bound 0.76%); 3.1% claims on 1,060 noise datasets
with a realistic background; best return-distribution forecast (log score) in 71 of 72 market-years against
GARCH-t, HAR and a LightGBM quantile model (15 markets, 2010-2023); better than LSTM and TCN in 435 of 435 US hourly
stock-years; 10 of 10 one-year stocks against zero-shot TimesFM 2.5; 18 of 66 planted patterns found in two-year
synthetic worlds (event study 6, LASSO 7).
Losses: volatility forecast (QLIKE) best in 30 of 72 vs LightGBM 35; pattern types outside its vocabulary (default
finds 2 of 121); release-day jumps without a calendar 0 of 5; dating when a pattern starts or stops 0 of 23.
Meaning of a pass: unlikely to be chance in that window and held on the unseen last third; not a forecast that the
pattern continues; not investment advice.
Full tables: https://github.com/MomenAhmed05/market-theory-engine/blob/main/docs/BENCHMARKS.md"""


def _run(data, name, days):
    # stdout carries the MCP messages: any progress text from the engine goes to stderr instead
    with contextlib.redirect_stdout(sys.stderr):
        t0 = time.time()
        res = api.scan(data, days=days)
        t1 = time.time()
        fc = api.forecast(data, days=days)
    return check.summary(name, res, fc, {"scan": t1 - t0, "forecast": time.time() - t1})


def mte_check(symbol: str, start: str, end: str, market: str = "um") -> str:
    """Test which readable patterns in a market's 5-minute bars survive a fair test (null tests on scrambled copies of
    the same data, then a check on the unseen last third). symbol: Binance symbol such as BTCUSDT; start / end: UTC
    dates (YYYY-MM-DD, end exclusive), 60 to 730 days apart; market: 'um' (USD-M perpetuals) or 'spot'. Takes
    minutes."""
    days = (check._utc(end) - check._utc(start)).days
    if not api.MIN_DAYS <= days <= api.DEFAULT_DAYS:
        return f"The window must be {api.MIN_DAYS} to {api.DEFAULT_DAYS} days long (got {days})."
    df = check.fetch_binance(symbol, start, end, market)
    return _run(df, f"{symbol.upper()} {market} {start} .. {end}", days)


def mte_check_file(path: str, days: int = 180) -> str:
    """Same as mte_check on a local .parquet or .csv file with columns ts (UTC), close, and optionally flow, volume.
    days: use the most recent N days (60 to 730)."""
    return _run(path, pathlib.Path(path).stem, int(days))


def mte_forecast(path: str, days: int = 180) -> str:
    """Past-only Student-t forecast of each 5-minute return for a local file: summary of location, scale and tails."""
    with contextlib.redirect_stdout(sys.stderr):
        fc = api.forecast(path, days=int(days))
    last = fc.iloc[-1]
    return (f"{len(fc):,} bars forecast (past-only). Mean scale {fc['sigma_bp'].mean():.1f} bp, median tail "
            f"parameter (dof) {fc['dof'].median():.1f}. Last bar {last['ts']}: location {last['mu_bp']:.2f} bp, scale "
            f"{last['sigma_bp']:.1f} bp, dof {last['dof']:.1f}, variance {last['var_bp2']:.1f} bp^2.")


def mte_scorecard() -> str:
    """What the engine has shown and where it loses (published numbers, with their scope)."""
    return SCORECARD


TOOLS = (mte_check, mte_check_file, mte_forecast, mte_scorecard)


def build_server():
    """The MCP server object with the four tools (needs the optional 'mcp' package)."""
    try:                                                    # MCP Python SDK 2.x
        from mcp.server.mcpserver import MCPServer as Server
    except ImportError:
        try:                                                # MCP Python SDK 1.x
            from mcp.server.fastmcp import FastMCP as Server
        except ImportError as e:
            raise SystemExit('The MCP server needs the mcp package: pip install "market-theory-engine[mcp]"') from e
    app = Server("market-theory-engine")
    for f in TOOLS:
        app.tool()(f)
    return app


def main():
    build_server().run()


if __name__ == "__main__":
    main()

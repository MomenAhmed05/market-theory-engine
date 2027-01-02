"""Quickstart: generate synthetic 5-minute bars and run the forecast; with --scan also the search and break dating.

Run:
    python examples/quickstart.py
    python examples/quickstart.py --scan     (also runs mechanism discovery and break dating)
"""
import argparse
import sys

import numpy as np
import pandas as pd

import market_theory_engine as mte


def synthetic_bars(days=150, seed=7):
    """Generate 5-minute bars with a planted 14:00 UTC weekday return effect."""
    rng = np.random.default_rng(seed)
    n = days * 288
    ts = pd.date_range("2023-01-02", periods=n, freq="5min", tz="UTC")
    r = rng.standard_t(5, size=n) * 0.0015
    clock = ((ts.hour == 14) & (ts.minute == 0) & (ts.day_of_week < 5)).astype(float)
    r = r + clock * 0.0020
    close = 100.0 * np.exp(np.cumsum(r))
    flow = rng.uniform(-1.0, 1.0, size=n)
    vol = rng.uniform(1e3, 5e3, size=n)
    return pd.DataFrame({
        "ts": ts, "close": close, "ret": r, "flow": flow, "volume": vol, "oi": np.nan,
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=150, help="window length in days (minimum 60)")
    ap.add_argument("--scan", action="store_true", help="also run mechanism discovery and break dating")
    args = ap.parse_args(argv)

    days = max(args.days, mte.MIN_DAYS)
    df = synthetic_bars(days)
    print(f"bars: {len(df):,}   {df['ts'].min()} .. {df['ts'].max()}")

    fc = mte.forecast(df, days=days, horizons=(12,))
    print(fc.head(5).to_string(index=False))
    print(f"forecast rows: {len(fc):,}   mean sigma {fc['sigma_bp'].mean():.2f} bp   "
          f"median dof {fc['dof'].median():.1f}")

    if args.scan:
        res = mte.scan(df, days=days)
        print(f"accepted programs: {len(res.get('accepted', []))}")
        for item in res.get("accepted", []):
            print("  -", item.get("family"), ":", mte.describe(item))
        dates = mte.date(df, findings=res, days=days)
        for d in dates:
            if d and d.get("declared"):
                print("  - break:", d["direction"], d["date"], f"(p={d['p']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

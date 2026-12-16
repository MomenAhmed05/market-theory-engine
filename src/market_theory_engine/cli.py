"""Command line interface: ``mte scan`` and ``mte forecast``."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from . import api


def _gain_of(item):
    for k in ("G", "I_exact", "G_exact", "S"):
        v = item.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _p_of(item):
    for k in ("p", "p_first_step_null", "p_state"):
        v = item.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _scan_summary(res):
    meta = res.get("world_meta", {})
    out = []
    out.append(f"Market Theory Engine {res.get('engine_version', api.__version__)}")
    out.append(f"data: {meta.get('world', '?')}   {meta.get('days', '?')} days   {meta.get('n_bars', '?'):,} bars"
               f"   {meta.get('start', '?')} .. {meta.get('end', '?')}")
    bs = res.get("B_star", {})
    if bs:
        out.append("baseline: " + "  ".join(f"{k}={v}" for k, v in sorted(bs.items())))
    acc = res.get("accepted", []) or []
    out.append("")
    if acc:
        out.append(f"Confirmed mechanisms ({len(acc)}):")
        for i, item in enumerate(acc, 1):
            g, p = _gain_of(item), _p_of(item)
            detail = []
            if g is not None:
                detail.append(f"gain {g:.2f} bits")
            if p is not None:
                detail.append(f"p = {p:.4g}")
            tail = ("   " + ", ".join(detail)) if detail else ""
            out.append(f"  {i}. [{item.get('family', '?')}] {api.describe(item)}{tail}")
    else:
        out.append("No confirmed mechanism in this window.")
    fams = res.get("families") or {}
    if fams:
        parts = []
        for fam, rec in fams.items():
            if fam.startswith("_"):
                continue
            if isinstance(rec, dict):
                ok = rec.get("accepted")
                if isinstance(ok, list):
                    ok = bool(ok)
                parts.append(f"{fam}:{'accepted' if ok else 'none'}")
        if parts:
            out.append("")
            out.append("families: " + "  ".join(parts))
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="mte",
        description="Market theory engine: mechanism discovery and density forecast on 5-minute market data.")
    parser.add_argument("--version", action="version", version=f"market-theory-engine {api.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("scan", help="discover mechanisms in a 5-minute market table")
    ps.add_argument("data", help=".parquet or .csv with columns ts, close and optional ret, flow, volume, oi")
    ps.add_argument("--days", type=int, default=api.DEFAULT_DAYS, help="window: most recent N days (default 730)")
    ps.add_argument("-o", "--out", default=None, help="findings JSON (default: <name>_findings.json)")
    ps.add_argument("--oov", action="store_true", help="also run the opt-in out-of-vocabulary family (see docs)")

    pf = sub.add_parser("forecast", help="per-bar conditional Student-t density forecast")
    pf.add_argument("data", help=".parquet or .csv with columns ts, close and optional ret, flow, volume, oi")
    pf.add_argument("--days", type=int, default=api.DEFAULT_DAYS, help="window: most recent N days (default 730)")
    pf.add_argument("-o", "--out", default=None, help="forecast file (default: <name>_forecast.parquet)")

    args = parser.parse_args(argv)
    stem = pathlib.Path(args.data).stem if not isinstance(args.data, pd.DataFrame) else "data"

    if args.command == "scan":
        res = api.scan(args.data, days=args.days, oov=True if args.oov else None)
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_findings.json")
        out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        print(_scan_summary(res))
        print(f"\nWrote findings to {out}")
        return 0
    if args.command == "forecast":
        fc = api.forecast(args.data, days=args.days)
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_forecast.parquet")
        if out.suffix.lower() == ".csv":
            fc.to_csv(out, index=False)
        else:
            fc.to_parquet(out, index=False)
        fin = fc[np.isfinite(fc["sigma_bp"])]
        print(f"Market Theory Engine {api.__version__}")
        print(f"data: {stem}   {len(fc):,} bars   {fc['ts'].min()} .. {fc['ts'].max()}")
        if len(fin):
            print(f"forecast bars: {len(fin):,}   mean sigma {fin['sigma_bp'].mean():.2f} bp   "
                  f"median dof {fin['dof'].median():.1f}")
        else:
            print("forecast bars: 0 (no scorable bars)")
        print(f"Wrote forecast to {out}")
        return 0
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())

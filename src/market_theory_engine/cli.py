"""Command line interface: ``mte check``, ``scan``, ``forecast``, ``date``, ``panel``, ``generate``."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from . import api


def _gain_of(item: dict) -> float | None:
    for k in ("G", "I_exact", "G_exact", "S"):
        v = item.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _p_of(item: dict) -> float | None:
    for k in ("p", "p_first_step_null", "p_state"):
        v = item.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _scan_summary(res: dict) -> str:
    meta = res.get("world_meta", {})
    out = [
        f"Market Theory Engine {res.get('engine_version', api.__version__)}",
        f"data: {meta.get('world', '?')}   {meta.get('days', '?')} days   {meta.get('n_bars', '?'):,} bars"
        f"   {meta.get('start', '?')} .. {meta.get('end', '?')}",
    ]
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


def _load_panel(path_str: str):
    p = pathlib.Path(path_str)
    if not p.exists():
        raise FileNotFoundError(p)
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(p)
    if suf == ".npz":
        z = np.load(p)
        key = "panel" if "panel" in z.files else z.files[0]
        return z[key]
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(p).to_numpy(dtype=np.float64)
    if suf in (".csv", ".tsv"):
        return pd.read_csv(p, sep="\t" if suf == ".tsv" else ",").to_numpy(dtype=np.float64)
    raise ValueError(f"unsupported panel file type: {suf}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="mte",
        description="Market Theory Engine v1.3: mechanism discovery, forecasting, break dating, panel unwind, and simulation.",
    )
    parser.add_argument("--version", action="version", version=f"market-theory-engine {api.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check", help="one command: data -> plain-English verdicts + card + optional reports")
    pc.add_argument("source", help="Binance symbol (e.g. BTCUSDT) or a .parquet / .csv file")
    pc.add_argument("--market", default="um", choices=["um", "spot"])
    pc.add_argument("--start", help="UTC start date, symbol mode")
    pc.add_argument("--end", help="UTC end date, exclusive, symbol mode")
    pc.add_argument("--days", type=int, default=None)
    pc.add_argument("-o", "--out", default="mte_check_out")
    pc.add_argument("--no-card", action="store_true")
    pc.add_argument("--cost-bp", type=float, default=None, dest="cost_bp")
    pc.add_argument("--holdout-days", type=int, default=None, dest="holdout_days")
    pc.add_argument("--date", action="store_true", help="also date structural breaks for accepted programs")
    pc.add_argument("--segment-selective", action="store_true", dest="segment_selective",
                    help="run segment-selective clock acceptance if full-window scan finds nothing")
    pc.add_argument("--report", action="store_true", help="also write standalone Markdown and HTML audit reports")

    ps = sub.add_parser("scan", help="discover mechanisms in a 5-minute market table")
    ps.add_argument("data", help=".parquet or .csv with columns ts, close and optional ret, flow, volume, oi")
    ps.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    ps.add_argument("-o", "--out", default=None)
    ps.add_argument("--oov", action="store_true", help="also run opt-in Residual OOV 2.0")
    ps.add_argument("--families", default=None, help="comma-separated subset of discovery families")

    pf = sub.add_parser("forecast", help="per-bar conditional Student-t density forecast")
    pf.add_argument("data")
    pf.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    pf.add_argument("--horizons", default="", help="comma-separated multi-step variance horizons (e.g. 12,288)")
    pf.add_argument("-o", "--out", default=None)

    pd_ = sub.add_parser("date", help="date start/stop structural breaks for accepted or segment-selected programs")
    pd_.add_argument("data")
    pd_.add_argument("--findings", default=None, help="existing findings JSON from mte scan")
    pd_.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    pd_.add_argument("--alpha", type=float, default=0.02)
    pd_.add_argument("--segment-selective", action="store_true", dest="segment_selective")
    pd_.add_argument("-o", "--out", default=None)

    pp = sub.add_parser("panel", help="detect latent forced-unwind factor across an asset panel")
    pp.add_argument("path", help=".npy / .npz / .parquet / .csv panel array")
    pp.add_argument("--max-days", type=int, default=5, dest="max_days")
    pp.add_argument("--hours-per-day", type=int, default=6, dest="hours_per_day")
    pp.add_argument("--raw-returns", action="store_true", dest="raw_returns",
                    help="treat input as raw returns and standardize causally before scoring")
    pp.add_argument("-o", "--out", default=None)

    pg = sub.add_parser("generate", help="fit the synthetic market generator and simulate a return path")
    pg.add_argument("data")
    pg.add_argument("--n-bars", type=int, default=None, dest="n_bars")
    pg.add_argument("--seed", type=int, default=1)
    pg.add_argument("-o", "--out", default=None)

    args = parser.parse_args(argv)
    if args.command == "check":
        from . import check

        try:
            rec = check.check(
                args.source, args.market, args.start, args.end, args.days, args.out,
                card=not args.no_card, cost_bp=args.cost_bp, holdout_days=args.holdout_days,
                run_date=args.date, segment_selective=args.segment_selective, report=args.report,
            )
        except (ValueError, FileNotFoundError) as e:
            print(f"mte check: {e}", file=sys.stderr)
            return 2
        print(rec["summary"])
        print("\nWrote: " + "  ".join(rec["paths"].values()))
        return 0

    stem = pathlib.Path(args.data).stem if hasattr(args, "data") and not isinstance(args.data, pd.DataFrame) else "data"

    if args.command == "scan":
        fams = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else None
        res = api.scan(args.data, days=args.days, families=fams, oov=True if args.oov else None)
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_findings.json")
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(_scan_summary(res))
        print(f"\nWrote findings to {out}")
        return 0

    if args.command == "forecast":
        hz = tuple(int(h.strip()) for h in args.horizons.split(",") if h.strip())
        fc = api.forecast(args.data, days=args.days, horizons=hz)
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_forecast.parquet")
        if out.suffix.lower() == ".csv":
            fc.to_csv(out, index=False)
        else:
            fc.to_parquet(out, index=False)
        fin = fc[np.isfinite(fc["sigma_bp"])]
        print(f"Market Theory Engine {api.__version__}")
        print(f"data: {stem}   {len(fc):,} bars   {fc['ts'].min()} .. {fc['ts'].max()}")
        if len(fin):
            print(f"forecast bars: {len(fin):,}   mean sigma {fin['sigma_bp'].mean():.2f} bp   median dof {fin['dof'].median():.1f}")
        else:
            print("forecast bars: 0 (no scorable bars)")
        print(f"Wrote forecast to {out}")
        return 0

    if args.command == "date":
        findings = json.loads(pathlib.Path(args.findings).read_text(encoding="utf-8")) if args.findings else None
        dates = api.date(
            args.data, findings=findings, days=args.days, alpha=args.alpha,
            segment_selective=bool(args.segment_selective),
        )
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_dates.json")
        out.write_text(json.dumps(dates, indent=1), encoding="utf-8")
        print(json.dumps(dates, indent=1))
        print(f"\nWrote dates to {out}")
        return 0

    if args.command == "panel":
        arr = _load_panel(args.path)
        res = api.scan_panel(
            arr, max_days=args.max_days, hours_per_day=args.hours_per_day,
            already_standardized=not bool(args.raw_returns),
        )
        pstem = pathlib.Path(args.path).stem
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{pstem}_panel.json")
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        best = res.get("best") or {}
        print(
            f"Panel forced-unwind: detected={res.get('detected')}   "
            f"best_days={best.get('n_days')}   diff={best.get('unwind_minus_shock')}"
        )
        print(f"Wrote panel result to {out}")
        return 0

    if args.command == "generate":
        from .baseline.generator import MTEGenV3
        from .stream import _read_any

        df, _ = _read_any(args.data)
        ts = pd.to_datetime(df["ts"], utc=True)
        if args.n_bars is not None and int(args.n_bars) > 0:
            step = ts.diff().dropna().median() if len(ts) > 1 else pd.Timedelta(minutes=5)
            ts = pd.date_range(ts.min(), periods=int(args.n_bars), freq=step, tz="UTC")
        gen = MTEGenV3().fit(df)
        sim = gen.simulate(ts, seed=int(args.seed))
        out = pathlib.Path(args.out) if args.out else pathlib.Path(f"{stem}_synth.parquet")
        if out.suffix.lower() == ".csv":
            sim.to_csv(out, index=False)
        else:
            sim.to_parquet(out, index=False)
        print(f"Simulated {len(sim):,} synthetic bars (seed={args.seed}) -> {out}")
        return 0

    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())

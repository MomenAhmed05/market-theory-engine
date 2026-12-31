"""Command line interface: ``mte check``, ``scan``, ``forecast``, ``date``, ``panel``, ``generate``."""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from . import api, view
from .stream import table_path


def _load_panel(path_str: str):
    p = pathlib.Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"file not found: {p}")
    suf = p.suffix.lower()
    if suf not in (".npy", ".npz", ".parquet", ".pq", ".csv", ".tsv"):
        raise ValueError(f"{p.name}: not a .npy, .npz, .parquet or .csv file")
    if suf in (".npy", ".npz"):
        try:
            z = np.load(p)
            a = z[("panel" if "panel" in z.files else z.files[0])] if suf == ".npz" else z
            return np.asarray(a, dtype=np.float64)
        except (ValueError, TypeError, IndexError, OSError) as e:
            raise ValueError(f"{p.name}: not a table of numbers") from e
    try:
        d = pd.read_parquet(p) if suf in (".parquet", ".pq") else pd.read_csv(p, sep="\t" if suf == ".tsv" else ",")
    except (ValueError, OSError) as e:
        raise ValueError(f"{p.name}: not a readable table") from e
    if d.shape[1] > 1 and not pd.api.types.is_numeric_dtype(d.iloc[:, 0]):
        d = d.iloc[:, 1:]                                # the first column holds the times
    bad = [str(c) for c in d.columns if not pd.api.types.is_numeric_dtype(d[c])]
    if bad:
        raise ValueError(f"{p.name}: column {bad[0]!r} is not numeric")
    return d.to_numpy(dtype=np.float64)


def _folder_files(names: list[str]) -> list[str]:
    """One folder means all table files in it. Windows does not expand ``*.csv``, so that is done here."""
    out: list[str] = []
    for x in names:
        p = pathlib.Path(x)
        if p.is_dir():
            out += sorted(str(q) for q in p.iterdir() if q.suffix.lower() in (".parquet", ".csv")) or [x]
        elif not p.exists() and any(c in x for c in "*?["):
            found = sorted(glob.glob(x))
            if not found:
                raise FileNotFoundError(f"no file matches {x}")
            out += found
        else:
            out.append(x)
    seen: set = set()
    for x in out:
        k = str(pathlib.Path(x).resolve()).lower() if pathlib.Path(x).exists() else x.lower()
        if k in seen:
            raise ValueError(f"given twice: {x}")
        seen.add(k)
    return out


def _one(files: list[str]) -> list[str]:
    if len(files) != 1:
        raise ValueError(f"needs one market, not {len(files)}; run it once for each file")
    return files


def _generator_table(path) -> tuple[pd.DataFrame, list[str]]:
    """Times and prices in order, or one sentence why no artificial market can be made."""
    from .stream import TS_NAMES, _names, _read_any

    df, _ = _read_any(path)
    low = {str(c).strip().lower(): c for c in df.columns}
    t = next((low[k] for k in TS_NAMES if k in low), None)
    if t is None or "close" not in low:
        raise ValueError(f"needs a time column (ts) and a price column (close); found: {_names(df)}")
    ts = pd.to_datetime(df[t], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError(f"{int(ts.isna().sum())} times are not readable, for example {str(df[t][ts.isna()].iloc[0])!r}")
    d = df.rename(columns={t: "ts", low["close"]: "close"}).assign(ts=ts).sort_values("ts", kind="stable").drop_duplicates("ts", keep="last")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    c = d["close"].dropna()
    if len(c) < 50:
        raise ValueError(f"only {len(c)} prices; at least 50 are needed")
    if c.max() == c.min():
        raise ValueError("the price never changes")
    for t, q, sure in df.attrs.get("splits", []):               # the generator learns from prices: put the older ones on the new scale
        if not sure:
            continue
        old = d["ts"] < pd.to_datetime(t, utc=True)
        for x in ("open", "high", "low", "close"):
            if x in low or x == "close":
                n = "close" if x == "close" else low[x]
                d[n] = pd.to_numeric(d[n], errors="coerce").astype(float).where(~old, pd.to_numeric(d[n], errors="coerce") * q)
    return d.reset_index(drop=True), list(df.attrs.get("notes", []))


def _findings(path: str) -> dict:
    try:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        d = None
    if not isinstance(d, dict) or not isinstance(d.get("accepted"), list):
        raise ValueError(f"{path}: not a findings file of mte scan")
    return d


def _at_least(args, name: str, low: float) -> None:
    x = getattr(args, name, None)
    if x is not None and not x >= low:                   # also catches "nan"
        raise ValueError(f"--{name.replace('_', '-')} must be {low:g} or more, not {x:g}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mte", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=view.GLOSSARY,
        description="Market Theory Engine: finds patterns in a market, tests them on unseen data and forecasts risk.",
    )
    parser.add_argument("--version", action="version", version=f"market-theory-engine {api.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("check", help="all in one: patterns, risk, card and reports")
    pc.add_argument("source", nargs="+", help="Binance symbol (e.g. BTCUSDT), or a .parquet / .csv file")
    pc.add_argument("--market", default="um", choices=["um", "spot"])
    pc.add_argument("--start", help="UTC start date, symbol mode")
    pc.add_argument("--end", help="UTC end date, exclusive, symbol mode")
    pc.add_argument("--days", type=int, default=None)
    pc.add_argument("-o", "--out", default="mte_check_out")
    pc.add_argument("--no-card", action="store_true")
    pc.add_argument("--cost-bp", type=float, default=None, dest="cost_bp", help="round-trip cost in bp, for the test of each pattern after costs")
    pc.add_argument("--holdout-days", type=int, default=None, dest="holdout_days", help="keep the last N days to test each pattern after costs")
    pc.add_argument("--plan-years", type=float, default=None, dest="plan_years",
                    help="you check this data again and again until N years of holdout are there: a stricter limit for TRADEABLE")
    pc.add_argument("--date", action="store_true", help="also find the start or stop day of each pattern")
    pc.add_argument("--segment-selective", action="store_true", dest="segment_selective",
                    help="with no pattern in the full history, look for one in a part of it")
    pc.add_argument("--report", action="store_true", help="also write a Markdown and an HTML report")

    pc.add_argument("--power", action="store_true",
                    help="also plant patterns of known size in copies of your data and report the size that the search finds in 80%% of them (slow)")
    pc.add_argument("--jobs", type=int, default=1, help="cores for --power; the numbers do not depend on it")

    ps = sub.add_parser("scan", help="find patterns only")
    ps.add_argument("data", nargs="+", help="a .parquet / .csv file (ts, close, optional ret, flow, volume, oi, x_*)")
    ps.add_argument("--exact", action="store_true", help="also run the exact search (always on from bars of one hour)")
    ps.add_argument("--entry-lag", type=int, default=0, dest="entry_lag", help="bars to wait between signal and entry")
    ps.add_argument("--pairs", action="store_true", help="also test an extreme state together with a second state")
    ps.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    ps.add_argument("-o", "--out", default=None)
    ps.add_argument("--oov", action="store_true", help="also let a learned model propose new kinds of rules (slow); for rules on your own x_ columns use --exact")
    ps.add_argument("--families", default=None, help="comma-separated rule families, for tests")

    pf = sub.add_parser("forecast", help="forecast the range of each next bar")
    pf.add_argument("data")
    pf.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    pf.add_argument("--horizons", default="", help="comma-separated multi-step variance horizons (e.g. 12,288)")
    pf.add_argument("-o", "--out", default=None)

    pd_ = sub.add_parser("date", help="find the day on which a pattern started or stopped")
    pd_.add_argument("data", nargs="+")
    pd_.add_argument("--findings", default=None, help="existing findings JSON from mte scan")
    pd_.add_argument("--days", type=int, default=api.DEFAULT_DAYS)
    pd_.add_argument("--alpha", type=float, default=0.02)
    pd_.add_argument("--segment-selective", action="store_true", dest="segment_selective")
    pd_.add_argument("-o", "--out", default=None)

    pp = sub.add_parser("panel", help="find a hidden forced seller in a panel of markets")
    pp.add_argument("path", help=".npy / .npz / .parquet / .csv panel array")
    pp.add_argument("--max-days", type=int, default=5, dest="max_days")
    pp.add_argument("--hours-per-day", type=int, default=6, dest="hours_per_day")
    pp.add_argument("--raw-returns", action="store_true", dest="raw_returns",
                    help="the file holds raw returns, not standardized ones")
    pp.add_argument("--keep-news", action="store_true", dest="keep_news",
                    help="also report a push over several days that does not come back (often news, not a seller)")
    pp.add_argument("-o", "--out", default=None)

    pg = sub.add_parser("generate", help="make an artificial market that behaves like yours")
    pg.add_argument("data")
    pg.add_argument("--n-bars", type=int, default=None, dest="n_bars")
    pg.add_argument("--seed", type=int, default=1)
    pg.add_argument("-o", "--out", default=None)

    for q in (pc, ps, pf, pd_):
        q.add_argument("--splits", choices=["auto", "keep", "drop"], default="auto",
                       help="share splits in unadjusted prices: take out the sure ones (auto), none (keep), also the possible ones (drop)")

    return parser


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):                   # a Windows console or pipe cannot print every file name
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        for name, low in (("days", 1), ("cost_bp", 0), ("holdout_days", 1), ("entry_lag", 0),
                          ("n_bars", 1), ("seed", 0), ("max_days", 1), ("hours_per_day", 1), ("jobs", 1)):
            _at_least(args, name, low)
        return _run(args)
    except (ValueError, OSError) as e:                   # wrong input: one sentence, no traceback
        gone = isinstance(e, FileNotFoundError) and e.filename
        print(f"mte {args.command}: " + (f"file not found: {e.filename}" if gone else str(e)), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print(f"mte {args.command}: stopped", file=sys.stderr)
        return 130


def _run(args) -> int:
    if args.command == "check":
        from . import check

        files = _one(_folder_files(args.source))
        rec = check.check(
            files[0], args.market, args.start, args.end, args.days, args.out,
            card=not args.no_card, cost_bp=args.cost_bp, holdout_days=args.holdout_days,
            run_date=args.date, segment_selective=args.segment_selective, report=args.report,
            splits=args.splits, power=args.power, n_jobs=args.jobs, plan_years=args.plan_years,
        )
        print(rec["summary"])
        print(view.saved(rec["paths"].values()))
        return 0

    stem = "data"
    if hasattr(args, "data"):
        files = _folder_files(args.data if isinstance(args.data, list) else [args.data])
        for f in files:
            table_path(f)
        args.data = _one(files)[0]
        stem = pathlib.Path(args.data).stem
        if getattr(args, "splits", "auto") != "auto":
            args.data = api.with_splits(args.data, args.splits)

    if args.command == "scan":
        out = view.out_file(args.out or f"{stem}_findings.json")
        fams = [f.strip() for f in args.families.split(",") if f.strip()] if args.families else None
        if fams == []:
            raise ValueError("--families names no rule family")
        cfg = api.EngineConfig(
            exact_entry_lag=int(args.entry_lag), exact_order=2 if args.pairs else 1,
        )
        exact = True if args.exact or args.pairs or args.entry_lag else None
        res = api.scan(args.data, days=args.days, families=fams, oov=True if args.oov else None, config=cfg, exact=exact)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("\n".join(view.head("scan", stem, res.get("world_meta") or {}, res.get("search_end")) + view.patterns(res)))
        print(view.saved([out]))
        return 0

    if args.command == "forecast":
        out = view.out_file(args.out or f"{stem}_forecast.parquet", (".parquet", ".csv"))
        try:
            hz = tuple(int(h.strip()) for h in args.horizons.split(",") if h.strip())
        except ValueError:
            raise ValueError(f"--horizons needs whole numbers of bars such as 12,288, not {args.horizons}") from None
        days = api._window(args.data, args.days)
        fc = api.forecast(args.data, days=days, horizons=hz)
        if out.suffix.lower() == ".csv":
            fc.to_csv(out, index=False)
        else:
            fc.to_parquet(out, index=False)
        step = pd.to_datetime(fc["ts"], utc=True).diff().median().total_seconds() / 60
        meta = {"start": fc["ts"].min(), "end": fc["ts"].max(), "n_bars": len(fc), "bar_minutes": step,
                **{k: v for k, v in api.prepare(args.data, days=days)[1].items() if k in ("notes", "coverage")}}
        print("\n".join(view.head("forecast", stem, meta) + view.risk(fc)))
        print(view.saved([out]))
        return 0

    if args.command == "date":
        out = view.out_file(args.out or f"{stem}_dates.json")
        if not 0.0 < args.alpha < 1.0:
            raise ValueError(f"--alpha must be between 0 and 1, not {args.alpha:g}")
        findings = _findings(args.findings) if args.findings else api.scan(args.data, days=args.days)
        dates = api.date(
            args.data, findings=findings, days=args.days, alpha=args.alpha,
            segment_selective=bool(args.segment_selective),
        )
        out.write_text(json.dumps(dates, indent=1), encoding="utf-8")
        print("\n".join(view.head("date", stem, findings.get("world_meta") or {}, findings.get("search_end")) + view.patterns(findings, dates=dates)))
        print(view.saved([out]))
        return 0

    if args.command == "panel":
        arr = _load_panel(args.path)
        out = view.out_file(args.out or f"{pathlib.Path(args.path).stem}_panel.json")
        res = api.scan_panel(
            arr, max_days=args.max_days, hours_per_day=args.hours_per_day,
            already_standardized=not bool(args.raw_returns), reversion_filter=not args.keep_news,
        )
        pstem = pathlib.Path(args.path).stem
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        best = res.get("best") or {}
        print("\n".join(view.head("panel", pstem, {}) + view.panel(res, best)))
        print(view.saved([out]))
        return 0

    if args.command == "generate":
        from .baseline.generator import MTEGenV3

        out = view.out_file(args.out or f"{stem}_synth.parquet", (".parquet", ".csv"))
        df, notes = _generator_table(args.data)
        ts = df["ts"]
        if args.n_bars is not None:
            step = ts.diff().dropna().median() if len(ts) > 1 else pd.Timedelta(minutes=5)
            ts = pd.date_range(ts.min(), periods=int(args.n_bars), freq=step, tz="UTC")
        gen = MTEGenV3().fit(df)
        sim = gen.simulate(ts, seed=int(args.seed))
        if out.suffix.lower() == ".csv":
            sim.to_csv(out, index=False)
        else:
            sim.to_parquet(out, index=False)
        print("\n".join(view.head("generate", stem, {"notes": notes}) + [view.row("made", f"{len(sim):,} artificial bar{'s' if len(sim) != 1 else ''}, seed {args.seed}")]))
        print(view.saved([out]))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())

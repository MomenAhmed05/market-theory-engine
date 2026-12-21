"""``mte check``: one command from a market name to plain-English verdicts, cards, and optional reports.

Uses only the public API (prepare, scan, forecast, date, describe, tradeable). Preserves exact
v1.2.3 default JSON keys and summary structure, with opt-in v1.3 additions:
  - ``run_date=True`` / ``segment_selective=True``: break dating with 90% CIs
  - ``report=True``: self-contained offline Markdown + HTML audit reports
  - DST-aware ``CLOCK-RET``, ``DATED`` (LOC/VOL), and ``OOV 2.0`` plain-English formatting
"""
from __future__ import annotations

import io
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd

from . import api
from .tradeable import tradeable as tradeable_column

CACHE = pathlib.Path.home() / ".cache" / "mte" / "binance"
_BASE = "https://data.binance.vision/data/{path}/{period}/klines/{s}/5m/{s}-5m-{when}.zip"
_PATH = {"um": "futures/um", "spot": "spot"}
_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _download(url: str, dest: pathlib.Path) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            print(f"  could not download {url}: {e}", file=sys.stderr)
        return False
    except Exception as e:
        print(f"  could not download {url}: {e}", file=sys.stderr)
        return False
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def _read_zip(f: pathlib.Path) -> pd.DataFrame:
    with zipfile.ZipFile(f) as z:
        raw = z.read(z.namelist()[0])
    hdr = raw[:9].lower().startswith(b"open_time")
    d = pd.read_csv(io.BytesIO(raw), header=0 if hdr else None)
    d.columns = _COLS[: d.shape[1]]
    return d


def fetch_binance(symbol: str, start, end, market: str = "um") -> pd.DataFrame:
    """5-minute klines from data.binance.vision for [start, end) -> DataFrame(ts, close, flow, volume)."""
    if market not in _PATH:
        raise ValueError("market must be 'um' (USD-M perpetuals) or 'spot'")
    symbol = symbol.upper()
    start, end = _utc(start), _utc(end)
    if end <= start:
        raise ValueError("end must be after start")
    frames = []
    months = pd.period_range(start.tz_localize(None), (end - pd.Timedelta(seconds=1)).tz_localize(None), freq="M")
    for m in months:
        f = CACHE / market / symbol / f"{symbol}-5m-{m}.zip"
        url = _BASE.format(path=_PATH[market], period="monthly", s=symbol, when=m)
        if _download(url, f):
            frames.append(_read_zip(f))
            continue
        lo = max(start, _utc(m.start_time)).normalize()
        hi = min(end, _utc(m.end_time))
        for day in pd.date_range(lo, hi, freq="D", inclusive="left" if hi == end else "both"):
            d = day.strftime("%Y-%m-%d")
            fd = CACHE / market / symbol / "daily" / f"{symbol}-5m-{d}.zip"
            if _download(_BASE.format(path=_PATH[market], period="daily", s=symbol, when=d), fd):
                frames.append(_read_zip(fd))
    if not frames:
        raise ValueError(
            f"no 5-minute data found for {symbol} ({market}) in {start.date()} .. {end.date()}; "
            "check the symbol on data.binance.vision"
        )
    k = pd.concat(frames, ignore_index=True)
    t = pd.to_numeric(k["open_time"])
    unit = "us" if t.max() > 1e14 else "ms"
    k["ts"] = pd.to_datetime(t, unit=unit, utc=True)
    k = k[(k["ts"] >= start) & (k["ts"] < end)].drop_duplicates("ts").sort_values("ts")
    vol = k["volume"].astype(float)
    tb = k["taker_buy_base"].astype(float)
    flow = np.where(vol > 0, (2.0 * tb - vol) / vol.where(vol > 0, 1.0), np.nan)
    return pd.DataFrame({
        "ts": k["ts"].to_numpy(),
        "close": k["close"].astype(float).to_numpy(),
        "flow": flow,
        "volume": vol.to_numpy(),
    })


_DAYS = {
    "DAILY": "Every day", "Wkday": "Weekdays", "MonThu": "Monday to Thursday", "TueThu": "Tuesday to Thursday",
    "MonFri": "Mondays and Fridays", "Mon": "Mondays", "Tue": "Tuesdays", "Wed": "Wednesdays",
    "Thu": "Thursdays", "Fri": "Fridays", "Sat": "Saturdays", "Sun": "Sundays",
    "GOTOBI": "Japanese settlement days (5th, 10th, ...)", "all": "Every day", "Mon-Fri": "Weekdays",
}
_KERN = {
    "PRICE+": "price tends to rise", "PRICE-": "price tends to fall",
    "REVERSAL": "the move before it tends to reverse",
    "FLOW+": "net buying tends to rise", "FLOW-": "net selling tends to rise",
}


def _dur(bars) -> str:
    m = 5 * abs(int(bars))
    if m % 60 == 0:
        return f"{m // 60} hour{'s' if m != 60 else ''}"
    return f"{m} minutes"


def _span(w, where: str = "") -> str:
    if str(w) == "1":
        return "the next 5-minute bar"
    return f"the next {w} five-minute bars ({_dur(w)})" + (f" {where}" if where else "")


def plain(item: dict) -> str:
    """One plain-English sentence for any v1.3 program family."""
    fam = item.get("family")
    a = item.get("actor")
    if fam in ("CLOCK-LOC", "CLOCK-FLOC", "CLOCK-VOL") and a and len(a) >= 3:
        clk, kern, w = str(a[0]), str(a[1]), a[2]
        days, _, tick = clk.rpartition("@") if "@" in clk else ("DAILY", "", clk)
        zone, hhmm = "UTC", tick.replace("DAILY_", "")
        for pre, z in (("NY_", "New York time"), ("LON_", "London time")):
            if hhmm.startswith(pre):
                zone, hhmm = z, hhmm[len(pre):]
        what = f"volatility changes ({kern})" if fam == "CLOCK-VOL" else _KERN.get(kern, kern)
        return f"{_DAYS.get(days, days)} at {hhmm} {zone}: {what} over {_span(w)}"
    p = item.get("program") if isinstance(item.get("program"), dict) else None
    if fam == "CLOCK-RET" and p:
        what = {"FLOW": "order flow (net buying or selling)", "PRICE": "price"}.get(p.get("kernel"), p.get("kernel"))
        where = "from that bar" if p.get("mode") == "in" else "from the next bar"
        zn = str(p.get("zone", "UTC"))
        zn_label = {"UTC": "UTC", "NY": "New York time", "LON": "London time"}.get(zn, zn)
        return (
            f"Every day at {p.get('slot')} {zn_label}: {what} follows the direction of the price move over the last "
            f"{_dur(p.get('T'))}, over {_span(p.get('w'), where)}"
        )
    if fam == "CLOCK-SIGNED" and p:
        what = {"f": "order flow (net buying or selling)", "r": "price"}.get(p.get("target", "r"), p.get("target"))
        src = {"RET": "price move", "FLOW": "order flow"}.get(p.get("source"), p.get("source"))
        k = int(p.get("k", 1))
        sign_from = f"the {src} over the previous {_dur(k)}" if k < 0 else f"the {src} in the first {_dur(k)} from that time"
        days = _DAYS.get(p.get("days", "all"), p.get("days"))
        fade = ", fading" if p.get("decay") == "exp" else ""
        return (
            f"{days} at {p.get('slot')} UTC: {what} follows the direction of {sign_from}, "
            f"over {_span(p.get('w'), 'from that time')}{fade}"
        )
    if fam == "DATED" and p:
        ds = str(p.get("day_set", p.get("dayset", "?"))).replace("_", " ").lower()
        what = "volatility changes" if p.get("kernel") == "VOL" else "price shifts"
        return f"On {ds} at {p.get('slot', p.get('clock_bin'))} {p.get('zone', 'UTC')}: {what} over {_span(p.get('w_post', 1))}"
    if fam == "OOV" and p:
        s1 = int(p.get("side", 1))
        cond = f"|{p.get('feature')}| >= {float(p.get('thr', 0.0)):.4g}" if s1 == 0 else (
            f"{p.get('feature')} {'>=' if s1 > 0 else '<='} {float(p.get('thr', 0.0)):.4g}"
        )
        if p.get("depth", 1) == 2 and p.get("feature2"):
            s2 = int(p.get("side2", 1))
            cond += (f" and |{p.get('feature2')}| >= {float(p.get('thr2', 0.0)):.4g}" if s2 == 0 else (
                f" and {p.get('feature2')} {'>=' if s2 > 0 else '<='} {float(p.get('thr2', 0.0)):.4g}"
            ))
        sf = f", signed by {p['sign_feat']}" if p.get("sign_feat") else ""
        return f"Residual OOV {p.get('kernel')}{sf} when {cond}, over {_span(p.get('w_post', 1))}"
    return api.describe(item)


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) else None


def verdicts(res: dict) -> list[dict]:
    """Plain-English verdict per accepted program, with the scan's own numbers."""
    kept = [c for c in (res.get("S2_confirm") or {}).get("candidates", []) if isinstance(c, dict) and c.get("kept")]
    out = []
    for item in res.get("accepted") or []:
        fam = item.get("family", "?")
        p = _num(item.get("p_first_step_null", item.get("p")))
        p_text = None if p is None else f"= {p:.3g}"
        if fam == "CLOCK-SIGNED":
            cs = (res.get("families") or {}).get("CLOCK-SIGNED") or {}
            a, hh = _num(cs.get("alpha_family")), cs.get("G_halves")
            p_text = None if a is None else f"< {a:.2g}"
            c = {"G_confirm": float(sum(hh)) if hh else None, "p_confirm": None}
        else:
            c = next((k for k in kept if k.get("family") == fam), {})
            if c in kept:
                kept.remove(c)
        out.append({
            "family": fam,
            "pattern": plain(item),
            "engine_text": api.describe(item),
            "p_null": p,
            "p_null_text": p_text,
            "gain_bits_search": _num(item.get("S", item.get("G"))),
            "gain_bits_unseen": _num(c.get("G_confirm")),
            "p_unseen": _num(c.get("p_confirm")),
        })
    return out


def _fmt_cost(cost_bp) -> str:
    return f"{float(cost_bp):g}"


def _trade_line(t: dict, cost_bp) -> str:
    c = cost_bp if cost_bp is not None else t.get("cost_bp")
    head = f"      tradeable at {_fmt_cost(c)} bp round trip: "
    if not t.get("computable"):
        return head + (t.get("reason") or "not computable for this family")
    v = t.get("verdict")
    if v == "NOT ASSESSED":
        return head + f"NOT ASSESSED ({t.get('reason') or 'no fresh holdout: the last third confirmed this pattern'})"
    if not t.get("n_firings"):
        where = "holdout" if t.get("holdout_from") else "unseen part"
        return head + f"{v} (no firing bars in the {where})"
    lo, hi = t["interval_bp"]
    return (
        head + f"{v} (net {t['net_bp']:.2f} bp, 95% CI {lo:.2f} .. {hi:.2f} bp, "
        f"n {t['n_firings']} firings, break-even {t['break_even_bp']:.2f} bp)"
    )


def summary(
    name: str,
    res: dict,
    fc=None,
    secs: dict | None = None,
    trade: list | None = None,
    cost_bp=None,
    holdout: dict | None = None,
    dates: list | None = None,
) -> str:
    """The text that ``mte check`` prints."""
    meta = res.get("world_meta", {})
    lines = [
        f"Market Theory Engine {res.get('engine_version', api.__version__)} - {name}",
        f"window: {meta.get('start')} .. {meta.get('end')}  ({meta.get('days')} days, {meta.get('n_bars', 0):,} bars)",
        f"search on the first two thirds, check on the unseen last third (from {res.get('search_end')})",
        "",
    ]
    v = verdicts(res)
    if v:
        lines.append(f"PASSED ({len(v)}): beat scrambled copies of the same data and held on the unseen part")
        for i, x in enumerate(v):
            extra = []
            if x["p_null_text"] is not None:
                extra.append(f"scrambled-copy p {x['p_null_text']}")
            if x["gain_bits_unseen"] is not None:
                extra.append(f"unseen-part gain {x['gain_bits_unseen']:.1f} bits")
            lines.append(f"  - {x['pattern']}" + (f"   ({', '.join(extra)})" if extra else ""))
            if dates is not None and i < len(dates) and isinstance(dates[i], dict):
                d = dates[i]
                if d.get("declared"):
                    ci = d.get("ci90_days")
                    ci_s = f", 90% CI days {ci[0]}..{ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
                    lines.append(f"      break date: {d.get('direction')} on {d.get('date')} (p={d.get('p'):.4g}{ci_s})")
                else:
                    lines.append(f"      break date: no break declared (p={d.get('p'):.4g})")
            if trade is not None and i < len(trade):
                lines.append(_trade_line(trade[i], cost_bp))
    else:
        lines.append("NOT SHOWN: no pattern in the engine's vocabulary passed in this window.")
        lines.append("  (That is not proof of no pattern: the engine misses many; see 'Where it fails' in the README.)")
        if dates:
            seg_hits = [d for d in dates if isinstance(d, dict) and d.get("declared")]
            if seg_hits:
                lines.append("  segment-selective dating found:")
                for d in seg_hits:
                    lines.append(f"    - {d.get('program_desc')}: {d.get('direction')} on {d.get('date')} (p={d.get('p'):.4g})")
    if trade is not None:
        lines += [
            "",
            "tradeable column: the cost is a flat round-trip assumption; spread + fees + slippage are the user's to set.",
        ]
        if holdout is not None:
            lines.append(
                f"holdout: the last {holdout['days']} days, {str(holdout['from'])[:10]} .. "
                f"{str(holdout['to'])[:10]} ({holdout['bars']:,} bars, not seen by the scan, which ran on the "
                f"{holdout['scan_days']}-day window before them); the tradeable verdicts use only this holdout."
            )
        else:
            lines.append(
                "no fresh holdout: the scan confirms patterns on its last third, so that window cannot test "
                "tradeability. Pass --holdout-days H (with --cost-bp): the scan runs on the window ending H days "
                "before the data end and the tradeable verdict uses only the last H days. Until then the verdict "
                "is NOT ASSESSED and the same-window number is diagnostic only (JSON 'same_window')."
            )
        lines.append(
            "The search covered many candidate programs (JSON 'tradeable' key: n_programs_searched). "
            "UNDETERMINED is a normal outcome. A TRADEABLE label is not evidence of a future edge."
        )
    if fc is not None and len(fc):
        fin = fc[np.isfinite(fc["sigma_bp"])]
        if len(fin):
            lines += [
                "",
                f"forecast: {len(fin):,} bars, mean sigma {fin['sigma_bp'].mean():.1f} bp, median dof "
                f"{fin['dof'].median():.1f} (past-only Student-t)",
            ]
    if secs:
        lines.append(f"run time: scan {secs['scan']:.0f} s, forecast {secs['forecast']:.0f} s")
    lines += [
        "A pass means: unlikely to be chance in this window and held on the unseen part. It does not mean the",
        "pattern will continue. Research software, not investment advice.",
    ]
    return "\n".join(lines)


def load(source, market: str = "um", start=None, end=None, days: int | None = None):
    src = pathlib.Path(str(source))
    if src.suffix.lower() in (".parquet", ".csv"):
        if not src.exists():
            raise FileNotFoundError(src)
        return src, src.stem, int(days or api.DEFAULT_DAYS)
    end_ts = _utc(end) if end else pd.Timestamp.now(tz="UTC").normalize()
    start_ts = _utc(start) if start else end_ts - pd.Timedelta(days=days or 180)
    sym = str(source).upper()
    print(f"downloading {sym} {market} 5-minute bars {start_ts.date()} .. {end_ts.date()} (Binance public data)")
    df = fetch_binance(sym, start_ts, end_ts, market)
    span = (df["ts"].max() - df["ts"].min()).days + 1
    n_days = int(min(days or span, span, api.DEFAULT_DAYS))
    if n_days < api.MIN_DAYS:
        raise ValueError(f"only {span} days of data: the engine needs at least {api.MIN_DAYS}")
    return df, f"{sym}_{market}_{start_ts.date()}_{end_ts.date()}", n_days


def check(
    source,
    market: str = "um",
    start=None,
    end=None,
    days: int | None = None,
    out: str = "mte_check_out",
    card: bool = True,
    cost_bp=None,
    holdout_days: int | None = None,
    run_date: bool = False,
    segment_selective: bool = False,
    report: bool = False,
) -> dict:
    """Run the whole check: load, scan, forecast, optional dating/tradeable/reports/card."""
    if cost_bp is not None:
        try:
            cost_val = float(cost_bp)
        except (TypeError, ValueError) as e:
            raise ValueError("cost_bp must be a finite number >= 0") from e
        if not np.isfinite(cost_val) or cost_val < 0:
            raise ValueError("cost_bp must be a finite number >= 0")
    holdout_n = None
    if holdout_days is not None:
        if cost_bp is None:
            raise ValueError("holdout_days needs cost_bp: pass --cost-bp as well")
        if isinstance(holdout_days, bool) or not isinstance(holdout_days, (int, np.integer)) or int(holdout_days) < 1:
            raise ValueError("holdout_days must be a positive integer")
        holdout_n = int(holdout_days)
    data, name, n_days = load(source, market, start, end, days)
    holdout, holdout_from, scan_data, scan_days = None, None, data, int(n_days)
    if holdout_n is not None:
        frame_full, _ = api.prepare(data, days=int(n_days))
        ts_full = pd.DatetimeIndex(frame_full["ts"])
        ts_full = ts_full.tz_convert("UTC") if ts_full.tz is not None else ts_full.tz_localize("UTC")
        holdout_from = pd.Timestamp(ts_full.max()).normalize() - pd.Timedelta(days=holdout_n - 1)
        in_scan = np.asarray(ts_full < holdout_from)
        scan_data = frame_full.loc[in_scan].reset_index(drop=True)
        scan_days = int(n_days) - holdout_n
        scan_days_actual = int(pd.DatetimeIndex(ts_full[in_scan]).normalize().nunique())
        if scan_days < api.MIN_DAYS or scan_days_actual < api.MIN_DAYS:
            raise ValueError(
                f"holdout_days {holdout_n} leaves only {scan_days_actual} days before the holdout for "
                f"the scan; the engine needs at least {api.MIN_DAYS} days"
            )
        if len(scan_data) == 0:
            raise ValueError(f"holdout_days {holdout_n} leaves no bars before the holdout for the scan")
        holdout = {
            "days": holdout_n,
            "from": str(holdout_from),
            "to": str(ts_full.max()),
            "bars": int(np.sum(np.asarray(ts_full >= holdout_from))),
            "scan_days": scan_days_actual,
        }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Degrees of freedom", category=RuntimeWarning)
        t0 = time.time()
        res = api.scan(scan_data, days=scan_days)
        t1 = time.time()
        fc = api.forecast(data, days=n_days)
        dates = None
        if run_date or segment_selective:
            dates = api.date(scan_data, findings=res, days=scan_days, segment_selective=bool(segment_selective))
    secs = {"scan": t1 - t0, "forecast": time.time() - t1}
    trade = None
    if cost_bp is not None:
        if holdout_from is not None:
            trade = tradeable_column(data, res, cost_bp=float(cost_bp), days=n_days, holdout_from=holdout_from)
        else:
            trade = tradeable_column(data, res, cost_bp=float(cost_bp), days=n_days)
    text = summary(
        name, res, fc, secs,
        trade=trade if cost_bp is not None else None,
        cost_bp=cost_bp if cost_bp is not None else None,
        holdout=holdout,
        dates=dates,
    )
    outd = pathlib.Path(out)
    outd.mkdir(parents=True, exist_ok=True)
    rec = {
        "name": name,
        "engine_version": res.get("engine_version"),
        "window": res.get("world_meta"),
        "search_end": res.get("search_end"),
        "verdicts": verdicts(res),
        "seconds": secs,
        "summary": text,
    }
    if trade is not None:
        rec["tradeable"] = trade
    if holdout is not None:
        rec["holdout"] = holdout
    if dates is not None:
        rec["dates"] = dates
    paths = {"result": outd / f"{name}.json", "findings": outd / f"{name}_findings.json"}
    paths["result"].write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    paths["findings"].write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if report:
        from .report import write_reports

        paths.update(write_reports(name, outd, res, fc=fc, dates=dates, trade=trade, holdout=holdout))
    if card:
        from .card import verdict_card

        frame, _ = api.prepare(data, days=n_days)
        paths["card"] = verdict_card(
            name, frame, res, outd / f"{name}_card.png",
            trade=trade if cost_bp is not None else None,
            cost_bp=float(cost_bp) if cost_bp is not None else None,
            holdout=holdout,
            dates=dates,
        )
    rec["paths"] = {k: str(v) for k, v in paths.items()}
    return rec

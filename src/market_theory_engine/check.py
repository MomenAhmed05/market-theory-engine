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
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile

import numpy as np
import pandas as pd

from . import api, view
from .stream import TS_NAMES, _read_any, table_path
from .tradeable import tradeable as tradeable_column

CACHE = pathlib.Path.home() / ".cache" / "mte" / "binance"
_BASE = "https://data.binance.vision/data/{path}/{period}/klines/{s}/5m/{s}-5m-{when}.zip"
_PATH = {"um": "futures/um", "spot": "spot"}
_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def _utc(x) -> pd.Timestamp:
    try:
        t = pd.Timestamp(x)
    except ValueError as e:
        raise ValueError(f"{x!r} is not a date; write it like 2025-01-31") from e
    if t is pd.NaT:
        raise ValueError("a date is missing; write it like 2025-01-31")
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _download(url: str, dest: pathlib.Path) -> bool:
    """True when the file is there, False when the archive does not have it."""
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for turn in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            why = e
        except OSError as e:                              # no connection, time-out
            why = getattr(e, "reason", e)
        if turn == 2:
            raise ValueError(f"no download from {url.split('/')[2]}: {why}")
        time.sleep(1 + turn)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")          # two runs can load the same file at the same time
    tmp.write_bytes(data)
    try:
        tmp.replace(dest)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        if not dest.exists():
            raise
    return True


def _read_zip(f: pathlib.Path) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(f) as z:
            raw = z.read(z.namelist()[0])
    except (zipfile.BadZipFile, IndexError) as e:
        f.unlink(missing_ok=True)
        raise ValueError(f"the download {f.name} was damaged and is deleted; run the command again") from e
    hdr = raw[:9].lower().startswith(b"open_time")
    d = pd.read_csv(io.BytesIO(raw), header=0 if hdr else None)
    d.columns = _COLS[: d.shape[1]]
    return d


def fetch_binance(symbol: str, start, end, market: str = "um") -> pd.DataFrame:
    """5-minute klines from data.binance.vision for [start, end) -> DataFrame(ts, close, flow, volume)."""
    from concurrent.futures import ThreadPoolExecutor

    if market not in _PATH:
        raise ValueError("market must be 'um' (USD-M perpetuals) or 'spot'")
    symbol = symbol.upper()
    start, end = _utc(start), _utc(end)
    if end <= start:
        raise ValueError(f"the end ({end.date()}) must be after the start ({start.date()})")
    now = pd.Timestamp.now(tz="UTC")
    if start >= now:
        raise ValueError(f"the start {start.date()} is in the future")
    end = min(end, now.normalize() + pd.Timedelta(days=1))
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
        days = [x.strftime("%Y-%m-%d") for x in pd.date_range(lo, hi, freq="D", inclusive="left" if hi == end else "both")]
        to = [CACHE / market / symbol / "daily" / f"{symbol}-5m-{d}.zip" for d in days]
        with ThreadPoolExecutor(16) as ex:
            got = list(ex.map(lambda q: _download(_BASE.format(path=_PATH[market], period="daily", s=symbol, when=q[0]), q[1]), zip(days, to)))
        frames += [_read_zip(f) for f, ok in zip(to, got) if ok]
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
    return f"the next {_dur(w)}" + (f" {where}" if where else "")


def plain(item: dict) -> str:
    """One plain-English sentence for any rule."""
    return re.sub(r"\b(next|last|previous|first) 1 (?=day|hour)", r"\1 ", _plain(item))


def _plain(item: dict) -> str:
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
    """The text that ``mte check`` prints. Run times stay in the JSON file."""
    lines = view.head("check", name, res.get("world_meta", {}) or {}, res.get("search_end")) + view.patterns(res, trade, cost_bp, holdout, dates)
    return "\n".join(lines + view.risk(fc))


def is_symbol(source) -> bool:
    """A coin symbol has letters and digits only; everything else is a path."""
    s = str(source)
    return s.replace("_", "").isalnum() and not pathlib.Path(s).exists()


def _between(path, start, end) -> pd.DataFrame:
    """The rows of a table file from ``start`` to the day before ``end``."""
    df, _ = _read_any(path)
    c = next((x for x in df.columns if str(x).strip().lower() in TS_NAMES), None)
    if c is None:
        return df
    t = pd.to_datetime(df[c], utc=True, errors="coerce")
    keep = (t >= _utc(start) if start else True) & (t < _utc(end) if end else True) & t.notna()
    if not keep.any():
        raise ValueError(f"no rows between {start or 'the first day'} and {end or 'the last day'}")
    out = df[keep].reset_index(drop=True)
    out.attrs["notes"] = list(df.attrs.get("notes", []))
    return out


def load(source, market: str = "um", start=None, end=None, days: int | None = None):
    src = pathlib.Path(str(source))
    if days is not None and int(days) < 1:
        raise ValueError(f"days must be 1 or more, not {days}")
    if not is_symbol(source):
        data = table_path(src, "for a coin, write the Binance symbol, for example BTCUSDT")
        if start or end:
            data = _between(data, start, end)
        return data, src.stem, int(days or api.DEFAULT_DAYS)
    end_ts = _utc(end) if end else pd.Timestamp.now(tz="UTC").normalize()
    start_ts = _utc(start) if start else end_ts - pd.Timedelta(days=days or 180)
    sym = str(source).upper()
    if start_ts < min(end_ts, pd.Timestamp.now(tz="UTC")):
        print(f"downloading {sym} {market} 5-minute bars {start_ts.date()} .. {end_ts.date()} (Binance public data)", file=sys.stderr)
    df = fetch_binance(sym, start_ts, end_ts, market)
    span = (df["ts"].max() - df["ts"].min()).days + 1
    n_days = int(min(days or span, span, api.DEFAULT_DAYS))
    if n_days < api.MIN_DAYS:
        raise ValueError(f"only {n_days} days of data; at least {api.MIN_DAYS} are needed")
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
            raise ValueError("cost_bp must be 0 or more") from e
        if not np.isfinite(cost_val) or cost_val < 0:
            raise ValueError("cost_bp must be 0 or more")
    holdout_n = None
    if holdout_days is not None:
        if cost_bp is None:
            raise ValueError("holdout_days needs cost_bp: pass --cost-bp as well")
        if isinstance(holdout_days, bool) or not isinstance(holdout_days, (int, np.integer)) or int(holdout_days) < 1:
            raise ValueError("holdout_days must be a whole number of 1 or more")
        holdout_n = int(holdout_days)
    outd = view.out_dir(out)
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
                f"a holdout of {holdout_n} days leaves {scan_days_actual} days for the search; at least {api.MIN_DAYS} are needed"
            )
        if len(scan_data) == 0:
            raise ValueError(f"a holdout of {holdout_n} days leaves no bars for the search")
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
        warnings.filterwarnings("ignore", message="Glyph .* missing")          # a file name in a script that the fonts do not have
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

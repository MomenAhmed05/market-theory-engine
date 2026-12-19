"""``mte check``: one command from a market name to plain-English verdicts and a shareable verdict card.

It uses only the public API (prepare, scan, forecast, describe); the engine itself is unchanged.

    mte check BTCUSDT --start 2022-10-01 --end 2023-01-01     # Binance USD-M perpetual, 5-minute bars
    mte check ETHUSDT --market spot --days 120                 # the most recent 120 days of spot data
    mte check my_bars.parquet                                  # your own data (ts, close[, flow, volume])

Data source in symbol mode: the Binance public data archive (data.binance.vision; free, no key; its own terms apply).
Monthly files are used, and daily files for a month that has no monthly file yet. Files are cached in
~/.cache/mte/binance. Order flow comes from the taker-buy volume: flow = (2 x taker buy - volume) / volume.

A pass means: unlikely to be chance in this window and it held on the unseen last third. It does not mean the
pattern will continue. NOT SHOWN means nothing in the engine's vocabulary passed; it is not proof that no pattern
exists.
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

CACHE = pathlib.Path.home() / ".cache" / "mte" / "binance"
_BASE = "https://data.binance.vision/data/{path}/{period}/klines/{s}/5m/{s}-5m-{when}.zip"
_PATH = {"um": "futures/um", "spot": "spot"}
_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades",
         "taker_buy_base", "taker_buy_quote", "ignore"]


def _utc(x):
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _download(url, dest):
    """Download url to dest (atomic: a partial file is never left in the cache). True if the file exists after."""
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code != 404:                                   # 404 = this file does not exist (yet): not an error
            print(f"  could not download {url}: {e}", file=sys.stderr)
        return False
    except Exception as e:  # noqa: BLE001 - network problem: report it and go on with the other files
        print(f"  could not download {url}: {e}", file=sys.stderr)
        return False
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def _read_zip(f):
    with zipfile.ZipFile(f) as z:
        raw = z.read(z.namelist()[0])
    hdr = raw[:9].lower().startswith(b"open_time")
    d = pd.read_csv(io.BytesIO(raw), header=0 if hdr else None)
    d.columns = _COLS[:d.shape[1]]                          # futures files have their own header names
    return d


def fetch_binance(symbol, start, end, market="um"):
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
        lo = max(start, _utc(m.start_time)).normalize()       # no monthly file yet: use the daily files
        hi = min(end, _utc(m.end_time))
        for day in pd.date_range(lo, hi, freq="D", inclusive="left" if hi == end else "both"):
            d = day.strftime("%Y-%m-%d")
            fd = CACHE / market / symbol / "daily" / f"{symbol}-5m-{d}.zip"
            if _download(_BASE.format(path=_PATH[market], period="daily", s=symbol, when=d), fd):
                frames.append(_read_zip(fd))
    if not frames:
        raise ValueError(f"no 5-minute data found for {symbol} ({market}) in {start.date()} .. {end.date()}; "
                         "check the symbol on data.binance.vision")
    k = pd.concat(frames, ignore_index=True)
    t = pd.to_numeric(k["open_time"])
    unit = "us" if t.max() > 1e14 else "ms"                 # Binance spot files switched to microseconds
    k["ts"] = pd.to_datetime(t, unit=unit, utc=True)
    k = k[(k["ts"] >= start) & (k["ts"] < end)].drop_duplicates("ts").sort_values("ts")
    vol = k["volume"].astype(float)
    tb = k["taker_buy_base"].astype(float)
    flow = np.where(vol > 0, (2.0 * tb - vol) / vol.where(vol > 0, 1.0), np.nan)
    return pd.DataFrame({"ts": k["ts"].to_numpy(), "close": k["close"].astype(float).to_numpy(),
                         "flow": flow, "volume": vol.to_numpy()})


_DAYS = {"DAILY": "Every day", "Wkday": "Weekdays", "MonThu": "Monday to Thursday", "TueThu": "Tuesday to Thursday",
         "MonFri": "Mondays and Fridays", "Mon": "Mondays", "Tue": "Tuesdays", "Wed": "Wednesdays",
         "Thu": "Thursdays", "Fri": "Fridays", "Sat": "Saturdays", "Sun": "Sundays",
         "GOTOBI": "Japanese settlement days (5th, 10th, ...)", "all": "Every day", "Mon-Fri": "Weekdays"}
_KERN = {"PRICE+": "price tends to rise", "PRICE-": "price tends to fall", "REVERSAL": "the move before it tends to reverse",
         "FLOW+": "net buying tends to rise", "FLOW-": "net selling tends to rise"}


def _dur(bars):
    """Five-minute bars -> plain duration ('24 hours', '30 minutes')."""
    m = 5 * abs(int(bars))
    if m % 60 == 0:
        return f"{m // 60} hour{'s' if m != 60 else ''}"
    return f"{m} minutes"


def _span(w, where=""):
    if str(w) == "1":
        return "the next 5-minute bar"
    return f"the next {w} five-minute bars ({_dur(w)})" + (f" {where}" if where else "")


def plain(item):
    """One plain-English sentence for the clock patterns; the engine's own description (describe) otherwise."""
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
        return (f"Every day at {p.get('slot')} UTC: {what} follows the direction of the price move over the last "
                f"{_dur(p.get('T'))}, over {_span(p.get('w'), where)}")
    if fam == "CLOCK-SIGNED" and p:
        what = {"f": "order flow (net buying or selling)", "r": "price"}.get(p.get("target", "r"), p.get("target"))
        src = {"RET": "price move", "FLOW": "order flow"}.get(p.get("source"), p.get("source"))
        k = int(p.get("k", 1))
        sign_from = f"the {src} over the previous {_dur(k)}" if k < 0 else f"the {src} in the first {_dur(k)} from that time"
        days = _DAYS.get(p.get("days", "all"), p.get("days"))
        fade = ", fading" if p.get("decay") == "exp" else ""
        return (f"{days} at {p.get('slot')} UTC: {what} follows the direction of {sign_from}, "
                f"over {_span(p.get('w'), 'from that time')}{fade}")
    return api.describe(item)


def _num(x):
    return float(x) if isinstance(x, (int, float)) and np.isfinite(x) else None


def verdicts(res):
    """Plain-English verdict per accepted program, with the scan's own numbers (nothing is recomputed)."""
    kept = [c for c in (res.get("S2_confirm") or {}).get("candidates", []) if isinstance(c, dict) and c.get("kept")]
    out = []
    for item in res.get("accepted") or []:
        fam = item.get("family", "?")
        p = _num(item.get("p_first_step_null", item.get("p")))
        p_text = None if p is None else f"= {p:.3g}"
        if fam == "CLOCK-SIGNED":
            # CLOCK-SIGNED has its own test: gain above the (1 - alpha) cut-off of its shifted-copy null, then a
            # gain > 0 on both halves of the unseen part. The scan stores no exact p, only that p < alpha.
            cs = (res.get("families") or {}).get("CLOCK-SIGNED") or {}
            a, hh = _num(cs.get("alpha_family")), cs.get("G_halves")
            p_text = None if a is None else f"< {a:.2g}"
            c = {"G_confirm": float(sum(hh)) if hh else None, "p_confirm": None}
        else:
            c = next((k for k in kept if k.get("family") == fam), {})
            if c in kept:
                kept.remove(c)
        out.append({"family": fam, "pattern": plain(item), "engine_text": api.describe(item), "p_null": p,
                    "p_null_text": p_text, "gain_bits_search": _num(item.get("S", item.get("G"))),
                    "gain_bits_unseen": _num(c.get("G_confirm")), "p_unseen": _num(c.get("p_confirm"))})
    return out


def summary(name, res, fc=None, secs=None):
    """The text that ``mte check`` prints."""
    meta = res.get("world_meta", {})
    lines = [f"Market Theory Engine {res.get('engine_version', api.__version__)} - {name}",
             f"window: {meta.get('start')} .. {meta.get('end')}  ({meta.get('days')} days, "
             f"{meta.get('n_bars', 0):,} bars)",
             f"search on the first two thirds, check on the unseen last third (from {res.get('search_end')})", ""]
    v = verdicts(res)
    if v:
        lines.append(f"PASSED ({len(v)}): beat scrambled copies of the same data and held on the unseen part")
        for x in v:
            extra = []
            if x["p_null_text"] is not None:
                extra.append(f"scrambled-copy p {x['p_null_text']}")
            if x["gain_bits_unseen"] is not None:
                extra.append(f"unseen-part gain {x['gain_bits_unseen']:.1f} bits")
            lines.append(f"  - {x['pattern']}" + (f"   ({', '.join(extra)})" if extra else ""))
    else:
        lines.append("NOT SHOWN: no pattern in the engine's vocabulary passed in this window.")
        lines.append("  (That is not proof of no pattern: the engine misses many; see 'Where it fails' in the README.)")
    if fc is not None and len(fc):
        fin = fc[np.isfinite(fc["sigma_bp"])]
        if len(fin):
            lines += ["", f"forecast: {len(fin):,} bars, mean sigma {fin['sigma_bp'].mean():.1f} bp, median dof "
                          f"{fin['dof'].median():.1f} (past-only Student-t)"]
    if secs:
        lines.append(f"run time: scan {secs['scan']:.0f} s, forecast {secs['forecast']:.0f} s")
    lines += ["A pass means: unlikely to be chance in this window and held on the unseen part. It does not mean the",
              "pattern will continue. Research software, not investment advice."]
    return "\n".join(lines)


def load(source, market="um", start=None, end=None, days=None):
    """(data, name, days) for a Binance symbol or a local .parquet / .csv file."""
    src = pathlib.Path(str(source))
    if src.suffix.lower() in (".parquet", ".csv"):
        if not src.exists():
            raise FileNotFoundError(src)
        return src, src.stem, int(days or api.DEFAULT_DAYS)
    end = _utc(end) if end else pd.Timestamp.now(tz="UTC").normalize()
    start = _utc(start) if start else end - pd.Timedelta(days=days or 180)
    sym = str(source).upper()
    print(f"downloading {sym} {market} 5-minute bars {start.date()} .. {end.date()} (Binance public data)")
    df = fetch_binance(sym, start, end, market)
    span = (df["ts"].max() - df["ts"].min()).days + 1
    n_days = int(min(days or span, span, api.DEFAULT_DAYS))
    if n_days < api.MIN_DAYS:
        raise ValueError(f"only {span} days of data: the engine needs at least {api.MIN_DAYS}")
    return df, f"{sym}_{market}_{start.date()}_{end.date()}", n_days


def check(source, market="um", start=None, end=None, days=None, out="mte_check_out", card=True):
    """Run the whole check: load, scan, forecast, print-ready summary, JSON files and (optionally) the card.

    Returns a dict with name, summary, verdicts, seconds and the paths written."""
    data, name, n_days = load(source, market, start, end, days)
    with warnings.catch_warnings():                         # numpy's harmless empty-slice notes; not for users
        warnings.filterwarnings("ignore", message="Degrees of freedom", category=RuntimeWarning)
        t0 = time.time()
        res = api.scan(data, days=n_days)
        t1 = time.time()
        fc = api.forecast(data, days=n_days)
    secs = {"scan": t1 - t0, "forecast": time.time() - t1}
    text = summary(name, res, fc, secs)
    outd = pathlib.Path(out)
    outd.mkdir(parents=True, exist_ok=True)
    rec = {"name": name, "engine_version": res.get("engine_version"), "window": res.get("world_meta"),
           "search_end": res.get("search_end"), "verdicts": verdicts(res), "seconds": secs, "summary": text}
    paths = {"result": outd / f"{name}.json", "findings": outd / f"{name}_findings.json"}
    paths["result"].write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    paths["findings"].write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if card:
        from .card import verdict_card
        frame, _ = api.prepare(data, days=n_days)
        paths["card"] = verdict_card(name, frame, res, outd / f"{name}_card.png")
    rec["paths"] = {k: str(v) for k, v in paths.items()}
    return rec

"""Public API of the market theory engine.

Two entry points:

    scan(data, days=730)      discover mechanisms in a 5-minute market table -> findings dict
    forecast(data, days=730)  per-bar conditional Student-t density forecast -> DataFrame

``data`` is a pandas DataFrame or a path to a .parquet / .csv file with columns:

    ts, close, ret, flow, volume, oi

``ts`` and ``close`` are required. ``ret`` (simple return, fraction) is derived from ``close`` when absent.
``flow`` (signed order flow), ``volume`` and ``oi`` (open interest) are optional and treated as missing when
absent. Timestamps are UTC, one row per 5-minute bar; missing bars are allowed.
"""
from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pandas as pd

from ._engine import pipeline, search_confirm, worlds

__version__ = "1.2.3"

DEFAULT_DAYS = 730          # the engine's design span: the most recent 2 years of bars
MIN_DAYS = 60               # below this there is too little history for the prequential fits

# Configuration of the engine build (identical to the settings of every headline result).
_ENGINE_CONFIG = {
    "auto": "clock",
    "bstar_force": "B1MT|B1MTL@zones",
    "cond": True,
    "cond_set": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
                 "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI"],
    "cross_max_q": 0.02,
    "cs_zones": ["UTC", "NY", "LON"],
    "families": ["CLOCK-LOC", "CLOCK-FLOC", "FLOW-STATE", "PERIODIC", "STATE-X", "CLOCK-RET", "DATED"],
    "flow_min_hist_days": 20,
    "hier_prior": {
        "corpus": {
            "doc": {"DAILY": [6, 6], "WEEKDAY": [1, 4], "WKSUBSET": [5, 2]},
            "n_ref": 2304,
            "target": {"f": 7, "r": 17},
            "type": {"DAILY": 12, "WEEKDAY": 5, "WKSUBSET": 7},
        },
        "corpus_file": "corpus.json",
        "path": "documented_schedules.json",
    },
    "info_rival": False,
    "n_rot": 600,
    "own_vol_background": True,
    "prior_n0": 30.0,
    "reach_fix": True,
    "select_exact": True,
    "state_null": "perworld",
    "statex_absflow": True,
    "statex_clockfund": ["TRET_288", "ZF1", "EMAF_48"],
    "statex_exact_in_null": True,
    "statex_exclude": ["SHOCK"],
    "statex_levels": [0.05, 0.01, 0.001],
    "statex_shock_states": True,
    "statex_short_states": True,
    "statex_wposts": [3, 6, 12, 24, 72],
    "tail_gpd_clock": {"frac": 0.1, "n0": 400},
    "vol_rival": True,
    "oov": False,                    # opt-in propose-distill-verify family; gated on held-out data, see scan()
}

_TS_NAMES = ("ts", "timestamp", "time", "datetime", "date")


def _read_any(data):
    """Read a DataFrame or a .parquet/.csv path. Returns (DataFrame, name)."""
    if isinstance(data, pd.DataFrame):
        return data.copy(), "data"
    path = pathlib.Path(data)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path), path.stem
    if suffix in (".csv", ".tsv", ".txt"):
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep), path.stem
    raise ValueError(f"unsupported data file type: {suffix} (use .parquet or .csv)")


def prepare(data, days=DEFAULT_DAYS):
    """Validate and standardise a market table into the world schema.

    Returns (frame, meta). ``frame`` has columns ts (UTC), close, ret, flow, volume, oi plus any cal_* columns
    found in the input, restricted to the most recent ``days`` calendar days.
    """
    df, name = _read_any(data)
    if df.empty:
        raise ValueError("data is empty")
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_c = next((cols[k] for k in _TS_NAMES if k in cols), None)
    close_c = cols.get("close")
    ret_c = cols.get("ret")
    if ts_c is None:
        raise ValueError("data needs a timestamp column: ts (or timestamp/time/datetime/date)")
    if close_c is None and ret_c is None:
        raise ValueError("data needs a close column (or a ret column)")
    ts = pd.to_datetime(df[ts_c], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps contain missing or unreadable values; expected UTC timestamps")
    work = pd.DataFrame({"ts": ts.to_numpy()})
    work["close"] = (pd.to_numeric(df[close_c], errors="coerce").astype(float).to_numpy()
                     if close_c is not None else np.nan)
    has_ret = ret_c is not None
    if has_ret:
        work["ret"] = pd.to_numeric(df[ret_c], errors="coerce").astype(float).to_numpy()
    for key in ("flow", "volume", "oi"):
        c = cols.get(key)
        work[key] = (pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
                     if c is not None else np.nan)
    for c in df.columns:
        lc = str(c).strip().lower()
        if (lc.startswith("cal_") or lc == "caldays") and lc not in work.columns:
            work[lc] = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
    work = work.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    # the engine works on a 5-minute UTC time grid: native bars of 5 minutes or a multiple of it (15 min, 1 h, 4 h,
    # 1 day) sit on their own grid slots; finer or off-grid bars would be dropped silently, so they are refused
    bar_min = (float(work["ts"].diff().dt.total_seconds().median()) / 60.0) if len(work) > 2 else 5.0
    if bar_min < 5.0 - 1e-9:
        raise ValueError(f"bars are {bar_min:g} minutes apart; the engine needs 5-minute bars or coarser "
                         "(resample first, e.g. df.resample('5min', on='ts').agg(...))")
    if abs(bar_min / 5.0 - round(bar_min / 5.0)) > 1e-6:
        raise ValueError(f"bar spacing {bar_min:g} minutes is not a multiple of 5 minutes")
    off = (work["ts"].dt.second != 0) | (work["ts"].dt.minute % 5 != 0)
    if off.any():
        raise ValueError(f"{int(off.sum())} timestamps are not on a 5-minute mark (e.g. {work['ts'][off].iloc[0]}); "
                         "use bar start times on :00, :05, ... (floor them with ts.dt.floor('5min'))")
    if not has_ret:
        work["ret"] = work["close"].pct_change(fill_method=None)
    last_day = work["ts"].max().tz_convert("UTC").normalize()
    start = last_day - pd.Timedelta(days=int(days) - 1)
    work = work.loc[work["ts"] >= start].reset_index(drop=True)
    n_days = int(work["ts"].dt.tz_convert("UTC").dt.normalize().nunique())
    if n_days < MIN_DAYS:
        raise ValueError(f"only {n_days} days of data in the window; the engine needs at least {MIN_DAYS} days "
                         f"(use more history or a larger days=)")
    base = ["ts", "close", "ret", "flow", "volume", "oi"]
    work = work[base + [c for c in work.columns if c not in base]]
    meta = {
        "world": name,
        "start": str(work["ts"].min()),
        "end": str(work["ts"].max()),
        "n_bars": int(len(work)),
        "bar_minutes": round(bar_min, 3),
        "days": int(days),
    }
    return work, meta


def _write_world(frame, directory, name):
    path = pathlib.Path(directory) / f"{name}.parquet"
    frame.to_parquet(path, index=False)
    return str(path)


def scan(data, days=DEFAULT_DAYS, families=None, oov=None):
    """Discover mechanisms in a 5-minute market table.

    The frozen families search the first two thirds of the window and every candidate is confirmed on
    the last third (a gain must be positive and its null test must pass).

    Out-of-vocabulary family (opt-in, ``oov=True``): gradient-boosted proposer heads on a generic feature matrix
    run on the complete supplied window (fit first two thirds, score last third); a head's extreme prediction
    bars are distilled into one readable feature-tail program. Gate (v1.2, background-matched): the world's
    background properties (volatility clustering, leverage, volume- and flow-volatility links, flow persistence,
    intraday profile, tails; daily medians) select its 25 nearest pure-background control worlds from a pool of
    three generators (data/oov_gate_v12.json); a head passes only if its statistic exceeds what such
    backgrounds produce (normalised conformal threshold, 5% per world). A world whose background lies outside
    the pool's span gets no OOV claim (``families['OOV']['heads'][h]['abstained']``). OOV programs that
    duplicate a frozen program (> 50% episode overlap) are dropped. ``oov_gate_mode='fixed'`` in the engine
    config reproduces the v1.1 fixed-threshold gate. Benchmark numbers: BENCHMARKS.md.

    Returns the findings dict (JSON-serialisable): ``accepted`` lists the confirmed programs, ``families`` the
    per-family records, ``S2_confirm`` the confirmation log, ``baseline`` the selected baseline member.
    ``families`` optionally restricts the frozen families to a subset (e.g. ``[]`` to run the OOV family alone
    with ``oov=True``).
    """
    frame, meta = prepare(data, days=days)
    with tempfile.TemporaryDirectory(prefix="mte_scan_") as root:
        world_path = _write_world(frame, root, meta["world"])
        work = pathlib.Path(root) / "work"
        work.mkdir(parents=True)
        # the WHOLE window is used: s2_search_confirm searches its first two thirds and confirms on the last third
        # (the benchmark harness, not this API, holds a later test period out)
        ptr = world_path
        pcfg = dict(pipeline.CFG, **_ENGINE_CONFIG)
        if families is not None:
            pcfg["families"] = list(families)
        if oov is not None:
            pcfg["oov"] = bool(oov)
        res, s2 = search_confirm.s2_search_confirm(ptr, dict(pcfg, oov_stage="scan"), str(work))
        res = dict(res)
        if pcfg.get("oov"):
            from ._engine import family_oov
            s_full, g_full = worlds._full(world_path, res["B_star"])
            oov = family_oov.oov_family(s_full, g_full, pcfg)
            acc = list(res.get("accepted", []))
            # an OOV program whose episodes lie > 50 % inside a frozen program's episodes, or inside a stronger OOV
            # program's, is a second description of the same structure: dropped (the frozen families' own rule)
            eps = []
            for x in acc:
                E = search_confirm._episodes(s_full, g_full, x)
                if E is not None and E.size:
                    eps.append((x["family"], E))
            kept, dedupe = [], []
            for x in sorted(oov.get("accepted_list", []), key=lambda v: -float(v["G_search"])):
                E = np.asarray(family_oov.episode_bars(s_full, x["program"]), np.int64)
                ov, by = 0.0, None
                for fam, e in eps:
                    o = float(np.isin(E, e).mean()) if E.size else 0.0
                    if o > ov:
                        ov, by = o, fam
                dedupe.append({"program": x["program"], "overlap": ov, "with": by, "dropped": ov > 0.5})
                if ov <= 0.5:
                    kept.append(x)
                    eps.append(("OOV", E))
            oov["dedupe"] = dedupe
            fams = dict(res.get("families") or {})
            fams["OOV"] = oov
            res["families"] = fams
            for x in kept:
                acc.append({"family": "OOV", "program": x["program"], "G": x["G_search"], "p": None})
            res["accepted"] = acc
            res["finding"] = "nothing found" if not acc else f"{len(acc)} accepted program(s)"
    res["S2_confirm"] = s2
    res["search_end"] = str(s2.get("search_end"))
    res["world_meta"] = meta
    res["engine_version"] = __version__
    return res


def forecast(data, days=DEFAULT_DAYS):
    """Per-bar conditional Student-t density forecast of the 5-minute return.

    Fits the engine's baseline ladder prequentially (every bar uses earlier bars only) and returns a DataFrame
    with one row per scored bar of the window (the pre-sample bars carry no forecast):

        ts          UTC bar time
        mu_bp       location of the return, basis points
        sigma_bp    Student-t scale of the return, basis points
        dof         degrees of freedom
        var_bp2     implied variance = sigma_bp^2 * dof / (dof - 2)   (basis points squared)
    """
    frame, meta = prepare(data, days=days)
    with tempfile.TemporaryDirectory(prefix="mte_fc_") as root:
        world_path = _write_world(frame, root, meta["world"])
        s = pipeline.load_world(world_path, pipeline.CFG["presample_days"])
        _best, _bits, grids = pipeline.ladder(s, force=_ENGINE_CONFIG["bstar_force"])
    g = grids["r"]
    ts = pd.DatetimeIndex(s["ts"])
    mu = np.asarray(g["mu"], float)
    sig = np.asarray(g["sig"], float)
    nu = np.asarray(g["nu"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(nu > 2, sig ** 2 * nu / (nu - 2), np.nan)
    fc = pd.DataFrame({"ts": ts, "mu_bp": mu, "sigma_bp": sig, "dof": nu, "var_bp2": var})
    fc = fc.loc[np.isfinite(fc["mu_bp"]) & np.isfinite(fc["sigma_bp"]) & np.isfinite(fc["dof"])]
    return fc.reset_index(drop=True)


def _n(k, unit="bar"):
    """'1 bar', '3 bars'."""
    return f"{k} {unit}" if str(k) in ("1", "-1") else f"{k} {unit}s"


def describe(item):
    """One-line human-readable description of an accepted program."""
    fam = item.get("family", "")
    p = item.get("program") if isinstance(item.get("program"), dict) else None
    actor = item.get("actor")
    if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC") and actor:
        kind = {"LOC": "return", "VOL": "volatility scale", "FLOC": "flow"}.get(fam.split("-")[1], fam)
        clk = str(actor[0])
        if clk.startswith("DAILY_"):
            clk = clk[len("DAILY_"):]
        return f"clock {clk}: {actor[1]} over {_n(actor[2])} after the tick ({kind})"
    if fam == "CLOCK-SIGNED" and p:
        tgt = {"r": "return", "f": "flow"}.get(p.get("target", "r"), p.get("target"))
        return (f"clock {p.get('slot')}: {p.get('source')} sign over {_n(p.get('k'))}, "
                f"{p.get('decay')} decay, {_n(p.get('w'))} ({tgt})")
    if fam == "CLOCK-RET" and p:
        return (f"clock {p.get('slot')}: {p.get('kernel')} follows the sign of the trailing {_n(p.get('T'))}, "
                f"{p.get('mode')} {_n(p.get('w'))}")
    if fam == "PERIODIC" and p:
        return (f"period {_n(p.get('P'))}, phase {p.get('phase')}: {p.get('kernel')} for {_n(p.get('w_post'))} "
                f"(sign {p.get('sign', 0)})")
    if fam == "STATE-X" and p:
        return f"state {p.get('state')} {p.get('side', '')} threshold: {p.get('kernel')} for {_n(p.get('w_post'))}"
    if fam == "FLOW-STATE" and isinstance(item.get("program"), list):
        a = item["program"]
        return f"trigger {a[0]} window {a[1]} {a[2]} level {a[3]}: {a[4]} for {_n(a[5])}"
    if fam == "DATED" and p:
        return f"dates {p.get('day_set')} at {p.get('slot', p.get('clock_bin'))} {p.get('zone')}: {_n(p.get('w_post'))}"
    if fam == "OOV" and p:
        edge = ">=" if p.get("side", 1) > 0 else "<="
        return (f"{p.get('kernel')} when {p.get('feature')} {edge} {p.get('thr'):.4g} "
                f"(extreme {p.get('q', 0) * 100:g}% tail), next {_n(p.get('w_post'))}")
    return str(p if p is not None else item)[:200]

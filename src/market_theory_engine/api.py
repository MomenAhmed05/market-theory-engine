"""Public API for Market Theory Engine v1.4 (in-memory, zero globals, pandas 2/3 proof)."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import math

import numpy as np
import pandas as pd

from .baseline import intraday as _intraday, ladder as _ladder
from .config import DEFAULT_DAYS, DEFAULT_FAMILIES, EngineConfig, MIN_DAYS, _Default
from .parallel import cores, one_blas_thread
from .stream import MarketStream, build_stream, prepare_frame

__version__ = "1.5.0"
__all__ = ["__version__", "DEFAULT_DAYS", "MIN_DAYS", "prepare", "forecast", "scan", "date", "scan_panel", "describe"]

# Bounded LRU cache (max 4 entries) for full-stream grids so api.scan() stays strictly
# JSON-serializable while api.date() avoids refitting the baseline ladder (~0.2s vs ~6s).
_GRIDS_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_GRIDS_CACHE_MAX = 4


def _cache_key(res: dict) -> tuple:
    meta = res.get("world_meta") or {}
    bs = tuple(sorted((res.get("B_star") or {}).items()))
    return (id(res), str(meta.get("end", "")), bs)


def _store_grids(res: dict, grids: dict) -> None:
    key = _cache_key(res)
    _GRIDS_CACHE[key] = grids
    _GRIDS_CACHE.move_to_end(key)
    while len(_GRIDS_CACHE) > _GRIDS_CACHE_MAX:
        _GRIDS_CACHE.popitem(last=False)


def _lookup_grids(res: dict, n_bars: int) -> dict | None:
    key = _cache_key(res)
    g = _GRIDS_CACHE.get(key)
    if g is not None and isinstance(g, dict) and "r" in g and int(g["r"]["z"].size) == int(n_bars):
        _GRIDS_CACHE.move_to_end(key)
        return g
    return None


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def _smallest_visible(s: MarketStream) -> dict:
    """Daily bars: the extra move on a pattern day that the search finds in about 4 of 5 cases.

    Measured on 1,440 made-up markets with weekday, turn-of-month and reversal patterns of four sizes and 5, 10 and
    20 years: about 8.4 (calendar) or 9.6 (after a move) normal days
    divided by the square root of the number of pattern days."""
    r = np.asarray(s.r, dtype=float)
    r = r[np.isfinite(r)]
    n = int(r.size)
    day = float(np.std(np.clip(r, *np.percentile(r, [0.5, 99.5])))) if n else 0.0
    size = lambda k, share: k * day / math.sqrt(max(n * share, 1.0))
    return {"days": n, "normal_day_bp": day, "one_weekday_bp": size(8.4, 0.2), "every_second_day_bp": size(9.6, 0.5)}


FAMILIES = (*DEFAULT_FAMILIES, "CLOCK-VOL")


def _known(names, known: tuple) -> tuple:
    bad = [x for x in names if x not in known]
    if bad:
        raise ValueError(f"unknown rule family {bad[0]!r}; use one of {', '.join(known)}")
    return tuple(names)


def _window(data, days):
    """All history for one daily market when the user names no window; two years hold only 500 daily bars."""
    if not isinstance(days, _Default):
        return days
    ts = pd.DatetimeIndex(prepare_frame(data, days=None, enforce_min_days=False)[0]["ts"])
    if len(ts) < 2 or float(np.median(np.diff(ts.as_unit("s").asi8))) < 86_400:
        return days
    return max(int((ts[-1] - ts[0]).days) + 1, int(days))


def prepare(data, days: int | None = DEFAULT_DAYS, splits: str = "auto") -> tuple[pd.DataFrame, dict]:
    """Validate and standardize a market table into the canonical UTC schema.

    A share split is taken out of the return of its bar. ``splits="keep"`` leaves it in, ``"drop"`` also takes out moves that
    may be a split. Give the table that comes back to any other function: a table with its own ``ret`` column is used as it is."""
    return prepare_frame(data, days=days, splits=splits)


def with_splits(data, splits: str) -> pd.DataFrame:
    """The whole table with this choice for splits."""
    f, meta = prepare_frame(data, days=None, enforce_min_days=False, splits=splits)
    f.attrs.update(notes=meta["notes"], rows=meta["coverage"]["rows_read"], splits=[])
    return f


def forecast(
    data,
    days: int | None = DEFAULT_DAYS,
    horizons: tuple[int, ...] = (),
    config: EngineConfig | None = None,
    return_meta: bool = False,
    n_jobs: int | None = None,
):
    """Per-bar strictly causal Student-t density & multi-step variance forecast.

    Zero temporary parquet round-trips. Works identically on pandas 2.3 (ns) and pandas 3.1 (us)
    and across 5m / 15m / 60m / 240m / 1d bar sizes.

    Daily or coarser bars use one model with short and long memory (``baseline/hx.py``). It learns from all history in
    the table; ``days`` only chooses which days are returned. Bars of 5 minutes to 4 hours average two forecasts: that of
    the ladder (all its members, weighted by their score on earlier days), and one like the daily model with two more inputs, the size of the move at the same time of day
    and the traded volume (``baseline/intraday.py``). The past score sets the share of the second one, from 25% to 75%.
    On 5- and 15-minute bars it speaks for the next hour only.

    The rows go up to the last bar of the table, also when its last day is not complete.

    ``n_jobs``: cores to use (1 when not given). The numbers do not depend on it.
    """
    cfg = config or EngineConfig()
    if n_jobs is not None:
        cfg = replace(cfg, n_jobs=int(n_jobs))
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=days, presample_days=cfg.presample_days, keep_incomplete_last_day=True      # the search needs whole days, a forecast does not
    )
    if not np.nanmax(np.abs(s.r), initial=0.0) > 0:
        raise ValueError("the price never changes, so there is nothing to forecast")
    hz = tuple(int(h) for h in horizons)
    if any(h < 1 or h > s.ts.size // 2 for h in hz):
        raise ValueError(f"each horizon must be from 1 to {s.ts.size // 2} bars (half of the table)")
    first = None
    if s.bar_steps >= 288 and cfg.daily_forecast_member and days is not None and not isinstance(data, MarketStream):
        first = pd.Timestamp(s.ts[0])
        s = build_stream(data, days=None, presample_days=cfg.presample_days)
    if s.bar_steps >= 288 and cfg.daily_forecast_member:
        # daily bars: one multi-horizon model, refitted monthly; no choice between models from a short first sample
        m, F = _ladder.fit_member(s, "r", cfg.daily_forecast_member + "@UTC", cfg, H=hz, causal_return=True)
        best, bits = {"r": cfg.daily_forecast_member + "@UTC"}, {}
        grids = {"r": {k: _ladder.to_grid(m, F, k) for k in ("z", "nu", "mu", "sig") + tuple(f"vh{h}" for h in hz)}}
    else:
        # 5-minute to 4-hour bars: a second model joins the ladder. On 5- and 15-minute bars it speaks for the next hour
        # only; longer horizons stay with the ladder.
        second = cfg.short_bar_forecast_member if s.bar_steps in (1, 3) else cfg.intraday_forecast_member if 12 <= s.bar_steps <= 48 else ""
        near = tuple(h for h in hz if s.bar_steps >= 12 or h * s.bar_steps <= 12)
        with cores(cfg.n_jobs):
            best, bits, grids = _ladder.ladder(s, cfg=cfg, H=hz, causal_return=True, past_choice=True, beside=(second, near) if second else None)
    g = {k: np.asarray(v, dtype=np.float64) for k, v in grids["r"].items() if k in ("mu", "sig", "nu") or k.startswith("vh")}
    bpd = 1 if s.bar_steps >= 288 else max(1, int(round(288 / s.bar_steps)))

    def variances(q):
        """Variance of the next bar and of the next h bars, from one fitted model."""
        v = _ladder.moment_variance(
            s.r, q["mu"], q["sig"], dof=q["nu"], bars_per_day=bpd,
            window_days=cfg.var_window_days, mode=cfg.var_mode,
            shrink_m0=cfg.var_shrink_m0, clip_u=cfg.var_clip_u,
        )
        return {0: v, **{h: _ladder.multi_step_variance(v, q["sig"], q[f"vh{h}"]) for h in hz if f"vh{h}" in q}}

    var = variances(g)
    mu, sig, nu = g["mu"], g["sig"], g["nu"]
    if "beside" in grids:        # the share of the second model follows its past score
        q = {k: np.asarray(v, dtype=np.float64) for k, v in grids["beside"].items()}
        share = _intraday.share(_intraday.score(s.r, q["mu"], q["sig"], q["nu"]), _intraday.score(s.r, mu, sig, nu),
                                np.asarray(s.ts_sec) // 86_400)
        for h, v in variances(q).items():
            var[h] = _intraday.mix(v, var[h], share, "geometric")
        mu, sig, nu = (_intraday.mix(q[k], old, share, how)
                       for k, old, how in (("mu", mu, "plain"), ("sig", sig, "geometric"), ("nu", nu, "harmonic")))
        best = {**best, "r_next": second}
    fc = pd.DataFrame({"ts": pd.DatetimeIndex(s.ts), "mu_bp": mu, "sigma_bp": sig, "dof": nu, "var_bp2": var[0]})
    for h in hz:
        fc[f"var_{h}_bp2"] = var[h]
    keep = np.isfinite(fc["mu_bp"]) & np.isfinite(fc["sigma_bp"]) & np.isfinite(fc["dof"])
    if first is not None:
        keep &= fc["ts"] >= first
    fc = fc.loc[keep].reset_index(drop=True)
    if return_meta:
        return fc, {"B_star": best, "ladder_bits": bits, "meta": s.meta}
    return fc


def _own_columns(s: MarketStream) -> list[str]:
    from .leaks import CARRY

    return sorted(set(s.exo) - {CARRY})


def _tries(cfg: EngineConfig, s: MarketStream) -> EngineConfig:
    """Counts this search if it has own columns: every other set of columns on the same prices is a new chance to be lucky."""
    from . import repeat

    use = _own_columns(s)
    k = repeat.searched({"market": (s.ts_sec, s.close)}, {x: {"market": (s.ts_sec, s.exo[x])} for x in use}) if use else None
    return replace(cfg, own_tries=max(int(cfg.own_tries), k)) if k else cfg


def scan(
    data,
    days: int | None = DEFAULT_DAYS,
    families: tuple[str, ...] | list[str] | None = None,
    oov: bool | None = None,
    config: EngineConfig | None = None,
    exact: bool | None = None,
    n_jobs: int | None = None,
) -> dict:
    """In-memory two-stage mechanism discovery (zero temp parquet I/O, zero globals).

    ``exact=True`` adds more questions with an exact whole-day-flip test (always on from bars of one hour). ``n_jobs``:
    cores to use; the result does not depend on it.

    Searches the first 2/3 of the window, confirms every candidate on the last 1/3 with
    safe non-day-multiple shift nulls and 2-half stability checks, optionally runs the
    self-calibrating out-of-vocabulary family (``oov=True``), and deduplicates >50% episode overlap.
    """
    from .discovery.exact_run import one_table
    from .discovery.pipeline import s2_search_confirm

    cfg = config or EngineConfig()
    if n_jobs is not None:
        cfg = replace(cfg, n_jobs=int(n_jobs))
    one_table(data)
    if exact is not None:
        cfg = replace(cfg, exact=bool(exact))
    if families is not None:
        cfg = replace(cfg, families=_known(families, FAMILIES))
    if oov is not None:
        cfg = replace(cfg, oov=bool(oov))
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=_window(data, days), presample_days=cfg.presample_days,
    )
    cfg = _tries(cfg, s)
    with cores(cfg.n_jobs), one_blas_thread():
        res, s2, grids_full = s2_search_confirm(s, cfg)
    res["S2_confirm"] = s2
    res["search_end"] = s2["search_end"]
    res["world_meta"] = s.meta
    res["engine_version"] = __version__
    if s.bar_steps >= 288:
        res["smallest_visible"] = _smallest_visible(s)
    if _own_columns(s) and not isinstance(data, MarketStream):
        from .leaks import hygiene

        res["hygiene"] = hygiene(data)
    out = _jsonable(res)
    _store_grids(out, grids_full)
    return out


def date(
    data,
    findings: dict | None = None,
    days: int | None = DEFAULT_DAYS,
    alpha: float = 0.02,
    segment_selective: bool = False,
    n_perm: int = 1999,
    config: EngineConfig | None = None,
) -> list[dict]:
    """Date start/stop/burst structural breaks for accepted or segment-selected programs."""
    from .discovery.dating import decide, date_program, segment_scan_clock

    from .discovery import exact_run

    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha}")
    if findings is not None and not (isinstance(findings, dict) and isinstance(findings.get("accepted"), list)):
        raise ValueError("the findings must be the result of a scan")
    cfg = config or EngineConfig()
    exact_run.one_table(data)
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=_window(data, days), presample_days=cfg.presample_days,
    )
    if findings is None:
        findings = scan(s, days=days, config=cfg)
    g_cached = _lookup_grids(findings, s.ts.size)
    if g_cached is not None:
        grids = g_cached
    else:
        best = findings.get("B_star")
        if best:
            grids = {}
            for fac in ("r", "f"):
                spec = best.get(fac, "none")
                if fac == "f" and (not s.has_flow or spec == "none"):
                    grids["f"] = {k: np.full(s.ts.size, np.nan, dtype=np.float64) for k in ("z", "nu", "mu", "sig")}
                else:
                    m, F = _ladder.fit_member(s, fac, spec, cfg, H=(), causal_return=True)
                    grids[fac] = {k: _ladder.to_grid(m, F, k) for k in ("z", "nu", "mu", "sig")}
        else:
            _, _, grids = _ladder.ladder(s, cfg=cfg, H=(), causal_return=True)

    progs = list(findings.get("accepted") or [])
    if segment_selective and not progs:
        a_seg = float(cfg.alpha) / 4.0 if s.has_flow else float(cfg.alpha) / 2.0
        seg_r = segment_scan_clock(s, grids["r"], cfg, target="r", alpha_family=a_seg)
        seg_f = (
            segment_scan_clock(s, grids["f"], cfg, target="f", alpha_family=a_seg, seed_rot=89_300_000)
            if s.has_flow
            else {"accepted": [], "segments_used": [], "note": "no flow"}
        )
        progs = list(seg_r.get("accepted") or []) + list(seg_f.get("accepted") or [])
        findings.setdefault("segment_scan", _jsonable({"r": seg_r, "f": seg_f, "accepted": progs}))

    zr = np.asarray(grids["r"]["z"], dtype=np.float64)
    zf = np.asarray(grids["f"]["z"], dtype=np.float64)
    out = []
    P1 = None
    for i, item in enumerate(progs):
        if str(item.get("family", "")).startswith("EXACT-"):
            from .discovery import exact

            P1 = P1 or exact.build_panel({"market": s}, {"market": grids})
            d = exact_run.date_items(P1, [item], cfg, alpha, n_perm)[0]
            out.append(_jsonable(d if d is None else {**d, "family": item.get("family"), "program_desc": describe(item)}))
            continue
        if item.get("family") == "OOV" and isinstance(item.get("program"), dict) and item.get("bars") is None:
            from .discovery.oov import episode_bars_for_grids

            item = {**item, "bars": episode_bars_for_grids(s, item["program"], grids, prior_n0=cfg.prior_n0)}
        d = date_program(s, zr, zf, item, alpha=alpha, n_perm=n_perm, seed=7 + i, cond_set=cfg.cond_set)
        if d is not None:
            d["family"] = item.get("family")
            d["program_desc"] = describe(item)
            if "segment" in item:
                d["segment"] = item["segment"]
        out.append(_jsonable(d))
    return decide(out, alpha)


def scan_panel(
    panel,
    max_days: int = 5,
    hours_per_day: int = 6,
    already_standardized: bool = True,
    min_history_days: int = 20,
    z_clip: float | None = 6.0,
    threshold_bits: float | None = None,
    min_unwind_minus_shock: float = 0.0,
    reversion_filter: bool = False,
    reversion_threshold: float = 1.35,
    history_panel=None,
) -> dict:
    """Hidden forced-unwind panel detector with optional reversion filter."""
    from .panel.unwind import scan_panel as _scan_panel

    return _jsonable(_scan_panel(
        panel, max_days=max_days, hours_per_day=hours_per_day,
        already_standardized=already_standardized, min_history_days=min_history_days,
        z_clip=z_clip, threshold_bits=threshold_bits,
        min_unwind_minus_shock=min_unwind_minus_shock,
        reversion_filter=reversion_filter,
        reversion_threshold=reversion_threshold,
        history_panel=history_panel,
    ))


def _n(k, unit="bar"):
    return f"{k} {unit}" if str(k) in ("1", "-1") else f"{k} {unit}s"


def _describe_exact(item: dict) -> str:
    p = item.get("program") or {}

    def tail(q):
        lv = 100 * float(q["level"])
        return f"{q['state']} in its {'top' if q['side'] == 'upper' else 'bottom'} {lv:.3g}%"

    w = f"next {_n(p.get('w_post'))}"
    if int(p.get("entry_lag", 0) or 0):
        w += f" after a {_n(p['entry_lag'])} wait"
    if item.get("family") == "EXACT-STATE":
        c = f" and {tail(p['cond'])}" if p.get("cond") else ""
        return f"when {tail(p)}{c}: {p.get('kernel')} for the {w}"
    if item.get("family") == "EXACT-CLOCK":
        t = f" x sign of the last {_n(p['trend_bars'])}" if p.get("trend_bars") else ""
        return f"{p.get('days')} {p.get('slot')} {p.get('zone')}: {p.get('kernel')}{t} for the {w}"
    if item.get("family") == "EXACT-CYCLE":
        return f"every {_n(p.get('period_bars'))}, phase {p.get('phase_bar')}: {p.get('kernel')} for the {w}"
    skip = ("w_post", "kernel", "target", "entry_lag", "slot_bar")
    return f"{', '.join(f'{k} {v}' for k, v in p.items() if k not in skip)}: {p.get('kernel')} for the {w}"


def describe(item: dict) -> str:
    """One-line human-readable description of an accepted program."""
    fam = item.get("family", "")
    if fam.startswith("EXACT-"):
        return _describe_exact(item)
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
        z = str(p.get("zone", "UTC"))
        zstr = f" {z}" if z != "UTC" else ""
        return (f"clock {p.get('slot')}{zstr}: {p.get('kernel')} {'moves against' if (item.get('sign') or 1) < 0 else 'follows'} the sign of the trailing {_n(p.get('T'))}, "
                f"{p.get('mode')} {_n(p.get('w'))}")
    if fam == "PERIODIC":
        # Handle BOTH nested item["program"] and flat pipeline dict (period_bars / phase_bar)!
        pp = p if p is not None else item
        period = pp.get("period_bars", pp.get("P"))
        phase = pp.get("phase_bar", pp.get("phase"))
        return (f"period {_n(period)}, phase {phase}: {pp.get('kernel')} for {_n(pp.get('w_post'))} "
                f"(sign {pp.get('sign', 0)})")
    if fam == "STATE-X" and p:
        return f"state {p.get('state')} {p.get('side', '')} threshold: {p.get('kernel')} for {_n(p.get('w_post'))}"
    if fam == "DATED" and p:
        return f"dates {p.get('day_set')} at {p.get('slot', p.get('clock_bin'))} {p.get('zone')}: {_n(p.get('w_post'))}"
    if fam == "OOV" and p:
        s1 = int(p.get("side", 1))
        cond = f"|{p.get('feature')}| >= {p.get('thr'):.4g}" if s1 == 0 else (
            f"{p.get('feature')} {'>=' if s1 > 0 else '<='} {p.get('thr'):.4g}"
        )
        return (f"{p.get('kernel')} when {cond} "
                f"(extreme {p.get('q', 0) * 100:g}% tail), next {_n(p.get('w_post'))}")
    return str(p if p is not None else item)[:200]

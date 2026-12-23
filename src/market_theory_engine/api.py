"""Public API for Market Theory Engine v1.3 (in-memory, zero globals, pandas 2/3 proof)."""
from __future__ import annotations

from collections import OrderedDict
import math

import numpy as np
import pandas as pd

from .baseline import ladder as _ladder
from .config import DEFAULT_DAYS, DEFAULT_FAMILIES, EngineConfig, MIN_DAYS
from .stream import MarketStream, build_stream, prepare_frame

__version__ = "1.3.1"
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


FAMILIES = (*DEFAULT_FAMILIES, "CLOCK-VOL")


def _known(names) -> tuple:
    bad = [x for x in names if x not in FAMILIES]
    if bad:
        raise ValueError(f"unknown rule family {bad[0]!r}; use one of {', '.join(FAMILIES)}")
    return tuple(names)


def prepare(data, days: int | None = DEFAULT_DAYS) -> tuple[pd.DataFrame, dict]:
    """Validate and standardize a market table into the canonical UTC schema."""
    return prepare_frame(data, days=days)


def forecast(
    data,
    days: int | None = DEFAULT_DAYS,
    horizons: tuple[int, ...] = (),
    config: EngineConfig | None = None,
    return_meta: bool = False,
):
    """Per-bar strictly causal Student-t density & multi-step variance forecast.

    Zero temporary parquet round-trips. Works identically on pandas 2.3 (ns) and pandas 3.1 (us)
    and across 5m / 15m / 60m / 240m / 1d bar sizes.
    """
    cfg = config or EngineConfig()
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=days, presample_days=cfg.presample_days
    )
    hz = tuple(int(h) for h in horizons)
    if any(h < 1 or h > s.ts.size // 2 for h in hz):
        raise ValueError(f"each horizon must be from 1 to {s.ts.size // 2} bars (half of the table)")
    best, bits, grids = _ladder.ladder(s, cfg=cfg, H=hz, causal_return=True)
    g = grids["r"]
    ts = pd.DatetimeIndex(s.ts)
    mu = np.asarray(g["mu"], dtype=np.float64)
    sig = np.asarray(g["sig"], dtype=np.float64)
    nu = np.asarray(g["nu"], dtype=np.float64)
    bpd = 1 if s.bar_steps >= 288 else max(1, int(round(288 / s.bar_steps)))
    var = _ladder.moment_variance(
        s.r, mu, sig, dof=nu, bars_per_day=bpd,
        window_days=cfg.var_window_days, mode=cfg.var_mode,
        shrink_m0=cfg.var_shrink_m0, clip_u=cfg.var_clip_u,
    )
    fc = pd.DataFrame({
        "ts": ts,
        "mu_bp": mu,
        "sigma_bp": sig,
        "dof": nu,
        "var_bp2": var,
    })
    for h in hz:
        fc[f"var_{h}_bp2"] = _ladder.multi_step_variance(var, sig, g[f"vh{h}"])
    fc = fc.loc[np.isfinite(fc["mu_bp"]) & np.isfinite(fc["sigma_bp"]) & np.isfinite(fc["dof"])].reset_index(drop=True)
    if return_meta:
        return fc, {"B_star": best, "ladder_bits": bits, "meta": s.meta}
    return fc


def scan(
    data,
    days: int | None = DEFAULT_DAYS,
    families: tuple[str, ...] | list[str] | None = None,
    oov: bool | None = None,
    config: EngineConfig | None = None,
) -> dict:
    """In-memory two-stage mechanism discovery (zero temp parquet I/O, zero globals).

    Searches the first 2/3 of the window, confirms every candidate on the last 1/3 with
    safe non-day-multiple shift nulls and 2-half stability checks, optionally runs the
    self-calibrating out-of-vocabulary family (``oov=True``), and deduplicates >50% episode overlap.
    """
    from dataclasses import replace
    from .discovery.pipeline import s2_search_confirm

    cfg = config or EngineConfig()
    if families is not None:
        cfg = replace(cfg, families=_known(families))
    if oov is not None:
        cfg = replace(cfg, oov=bool(oov))
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=days, presample_days=cfg.presample_days,
    )
    res, s2, grids_full = s2_search_confirm(s, cfg)
    res["S2_confirm"] = s2
    res["search_end"] = s2["search_end"]
    res["world_meta"] = s.meta
    res["engine_version"] = __version__
    out = _jsonable(res)
    _store_grids(out, grids_full)
    return out


def date(
    data,
    findings: dict | None = None,
    days: int | None = DEFAULT_DAYS,
    alpha: float = 0.02,
    segment_selective: bool = False,
    n_perm: int = 400,
    config: EngineConfig | None = None,
) -> list[dict]:
    """Date start/stop/burst structural breaks for accepted or segment-selected programs."""
    from .discovery.dating import date_program, segment_scan_clock

    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, not {alpha}")
    if findings is not None and not (isinstance(findings, dict) and isinstance(findings.get("accepted"), list)):
        raise ValueError("the findings must be the result of a scan")
    cfg = config or EngineConfig()
    s = data if isinstance(data, MarketStream) else build_stream(
        data, days=days, presample_days=cfg.presample_days,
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
    for i, item in enumerate(progs):
        d = date_program(s, zr, zf, item, alpha=alpha, n_perm=n_perm, seed=7 + i, cond_set=cfg.cond_set)
        if d is not None:
            d["family"] = item.get("family")
            d["program_desc"] = describe(item)
            if "segment" in item:
                d["segment"] = item["segment"]
        out.append(_jsonable(d))
    return out


def scan_panel(
    panel,
    max_days: int = 5,
    hours_per_day: int = 6,
    already_standardized: bool = True,
    min_history_days: int = 20,
    z_clip: float | None = 6.0,
    threshold_bits: float = 0.0,
    min_unwind_minus_shock: float = 0.0,
    reversion_filter: bool = False,
    reversion_threshold: float = 0.8308255426028883,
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


def describe(item: dict) -> str:
    """One-line human-readable description of an accepted program (fixes PERIODIC bug)."""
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
        z = str(p.get("zone", "UTC"))
        zstr = f" {z}" if z != "UTC" else ""
        return (f"clock {p.get('slot')}{zstr}: {p.get('kernel')} follows the sign of the trailing {_n(p.get('T'))}, "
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

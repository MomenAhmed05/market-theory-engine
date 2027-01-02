"""Extra ``tradeable`` output for accepted programs: a leverage-free cost check per firing on a fresh holdout.

This is ADDITIVE. It changes no existing output, number, acceptance decision or default behaviour of scan(),
forecast(), check() without --cost-bp, the CLI without --cost-bp or the MCP tools.

Details:
  - DST-aware CLOCK-RET zone support (respects ``program["zone"]`` instead of hardcoding UTC).
  - Uses canonical ``stream._read_any`` and ``stream.TS_NAMES`` (pandas 2/3 safe Timestamp comparisons).
  - Strict fresh-holdout enforcement: ``holdout_from`` must be strictly after ``result["world_meta"]["end"]``.
"""
from __future__ import annotations

import re
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats as _scipy_stats

from . import api, blocks
from .stream import TS_NAMES, _read_any, build_stream

BOOT_N = 10_000
BOOT_SEED = 20261220
COST_ASSUMPTION = (
    "cost is a flat round-trip assumption: spread + fees + slippage are the user's to set; "
    "applied once per firing, no leverage, no compounding"
)
NO_HOLDOUT_REASON = "no fresh holdout: the last third confirmed this pattern"
_SAME_WINDOW_KEYS = (
    "n_firings", "gross_bp", "net_bp", "interval_bp", "gross_interval_bp", "break_even_bp",
    "verdict", "cost_bp_mean", "cost_bp_min", "cost_bp_max", "big_move_trades",
)
COST_ASSUMPTION_PER_BAR = (
    "cost_bp is a per-bar round-trip schedule: half the entry-bar cost and half the exit-bar "
    "cost is charged per firing; cost_bp is the mean per-firing cost; spread + fees + slippage "
    "are the user's to set; applied once per firing, no leverage, no compounding"
)
_SUPPORTED = (
    "only CLOCK-LOC price kernels (PRICE+, PRICE-, REVERSAL), CLOCK-SIGNED with target r and "
    "CLOCK-RET with return kernel PRICE can be scored"
)
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_ZONES = {"NY": "America/New_York", "LON": "Europe/London"}


class _NotComputable(Exception):
    """A program whose firing bars cannot be scored as a return trade."""


def _dow(ts: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(ts.day_of_week)


def _cost(cost_bp) -> float:
    try:
        c = float(cost_bp)
    except (TypeError, ValueError) as e:
        raise ValueError("cost_bp must be a finite number >= 0") from e
    if not np.isfinite(c) or c < 0:
        raise ValueError("cost_bp must be a finite number >= 0")
    return c


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _gotobi(ts: pd.DatetimeIndex) -> np.ndarray:
    """Tokyo gotobi settlement days on the UTC grid: 5/10/15/20/25/month-end, weekend -> previous Friday."""
    days = pd.DatetimeIndex(pd.unique(np.asarray(ts.normalize())))
    target = set()
    for d in days:
        last = (d + pd.offsets.MonthEnd(0)).day
        if d.day in (5, 10, 15, 20, 25) or d.day == last:
            t = d
            while t.day_of_week >= 5:
                t -= pd.Timedelta(days=1)
            target.add(t)
    return np.asarray(ts.normalize().isin(list(target)))


def _day_mask(ts: pd.DatetimeIndex, name) -> np.ndarray:
    """Boolean mask for the engine's clock day masks on UTC timestamps."""
    name = "all" if name in (None, "") else str(name)
    dow = _dow(ts)
    if name in ("all", "DAILY", "UTC"):
        return np.ones(len(ts), bool)
    if name in _DAYS:
        return dow == _DAYS.index(name)
    if name == "MonThu":
        return dow <= 3
    if name == "TueThu":
        return (dow >= 1) & (dow <= 3)
    if name == "MonFri":
        return (dow == 0) | (dow == 4)
    if name in ("Mon-Fri", "Wkday"):
        return dow <= 4
    if name == "GOTOBI":
        return _gotobi(ts)
    dom = np.asarray(ts.day)
    if name == "MS":
        return dom == 1
    if name == "D15":
        return dom == 15
    is_me = np.asarray(ts.is_month_end) | np.asarray((ts + pd.Timedelta(days=1)).day == 1)
    if name == "ME":
        return is_me
    if name.endswith("|ME"):
        base = name[:-3]
        if base in _DAYS:
            return (dow == _DAYS.index(base)) | is_me
        raise ValueError(f"unsupported day mask {name!r}")
    if len(name) == 6 and name[:3] in _DAYS and name[3:] in _DAYS:
        return (dow == _DAYS.index(name[:3])) | (dow == _DAYS.index(name[3:]))
    raise ValueError(f"unsupported day mask {name!r}")


def _split_clock(clock: str) -> tuple[str, str, int, int]:
    """'Wkday@14:00' / 'DAILY_14:00' / 'NY_09:35' / 'DAILY_NY_09:35' -> (day mask, zone, hour, minute)."""
    s = str(clock)
    if s.startswith("DAILY_"):
        s = s[len("DAILY_"):]
    zone = "UTC"
    for pre, z in (("NY_", "NY"), ("LON_", "LON")):
        if s.startswith(pre):
            zone, s = z, s[len(pre):]
            break
    if "@" in s:
        mask_name, _, hhmm = s.rpartition("@")
    else:
        mask_name, hhmm = "all", s
    if zone != "UTC" and mask_name != "all":
        raise ValueError(f"conditional local clock {clock!r} is not supported")
    parts = hhmm.split(":")
    if len(parts) != 2:
        raise ValueError(f"unsupported clock {clock!r}")
    try:
        hh, mm = int(parts[0]), int(parts[1])
    except ValueError as e:
        raise ValueError(f"unsupported clock {clock!r}") from e
    if not (0 <= hh <= 23 and 0 <= mm <= 55 and mm % 5 == 0):
        raise ValueError(f"unsupported clock time {clock!r}")
    return mask_name, zone, hh, mm


def _clock_indices(ts: pd.DatetimeIndex, clock: str) -> np.ndarray:
    mask_name, zone, hh, mm = _split_clock(clock)
    dm = _day_mask(ts, mask_name)
    loc = ts if zone == "UTC" else ts.tz_convert(_ZONES[zone])
    tm = (np.asarray(loc.hour) == hh) & (np.asarray(loc.minute) == mm)
    return np.flatnonzero(dm & tm)


def _parse_hhmm(slot, slot_bar=None) -> tuple[int, int]:
    if slot is None and slot_bar is not None:
        try:
            sb = int(slot_bar)
        except (TypeError, ValueError) as e:
            raise ValueError("invalid slot_bar") from e
        if not 0 <= sb < 288:
            raise ValueError(f"slot_bar {sb} out of range")
        return sb // 12, (sb % 12) * 5
    if slot is None:
        raise ValueError("program has no slot")
    parts = str(slot).split(":")
    if len(parts) != 2:
        raise ValueError(f"unsupported slot {slot!r}")
    try:
        hh, mm = int(parts[0]), int(parts[1])
    except ValueError as e:
        raise ValueError(f"unsupported slot {slot!r}") from e
    if not (0 <= hh <= 23 and 0 <= mm <= 55 and mm % 5 == 0):
        raise ValueError(f"unsupported slot time {slot!r}")
    return hh, mm


def _slot_indices(ts: pd.DatetimeIndex, slot=None, slot_bar=None, zone="UTC", day_mask="all") -> np.ndarray:
    hh, mm = _parse_hhmm(slot, slot_bar)
    loc = ts if zone == "UTC" else ts.tz_convert(_ZONES[zone])
    tm = (np.asarray(loc.hour) == hh) & (np.asarray(loc.minute) == mm)
    if day_mask in (None, "all"):
        return np.flatnonzero(tm)
    return np.flatnonzero(tm & _day_mask(ts, day_mask))


def _req_int(d: dict, key: str, label: str | None = None) -> int:
    v = d.get(key)
    if v is None or isinstance(v, bool):
        raise _NotComputable(f"missing or invalid {label or key}")
    try:
        return int(v)
    except (TypeError, ValueError) as e:
        raise _NotComputable(f"missing or invalid {label or key}") from e


def _kernel_kind(kernel: str):
    if kernel == "PRICE+":
        return "PRICE", 1.0
    if kernel == "PRICE-":
        return "PRICE", -1.0
    m = re.fullmatch(r"REVERSAL(\d*)", kernel)
    if m:
        wp = int(m.group(1)) if m.group(1) else 1
        if wp >= 1:
            return "REVERSAL", wp
    return None


def _clock_loc_program(item, ts, n, r_bp):
    actor = item.get("actor")
    if not isinstance(actor, (list, tuple)) or len(actor) < 3:
        raise _NotComputable("CLOCK-LOC item has no actor [clock, kernel, w]")
    clock, kernel = str(actor[0]), str(actor[1])
    try:
        w = int(actor[2])
    except (TypeError, ValueError) as e:
        raise _NotComputable(f"invalid window {actor[2]!r}") from e
    if w < 1:
        raise _NotComputable(f"invalid window {w}")
    kind = _kernel_kind(kernel)
    if kind is None:
        raise _NotComputable(f"kernel {kernel!r} is not a price kernel")
    try:
        idx = _clock_indices(ts, clock)
    except ValueError as e:
        raise _NotComputable(str(e)) from e
    weights = np.ones(w, dtype=float)
    if kind[0] == "PRICE":
        sign0 = float(kind[1])

        def prep_price(t):
            return sign0, t, weights, t

        return idx, prep_price
    wp = int(kind[1])

    def prep_reversal(t):
        if t < wp:
            return None
        seg = r_bp[t - wp : t]
        if not np.all(np.isfinite(seg)):
            return None
        s = float(seg.sum())
        if s == 0.0:
            return None
        return (-1.0 if s > 0 else 1.0), t, weights, t

    return idx, prep_reversal


def _clock_signed_program(item, ts, n, r_bp, flow):
    p = item.get("program")
    if not isinstance(p, dict):
        raise _NotComputable("CLOCK-SIGNED item has no program dict")
    tgt = p.get("target", "r")
    if tgt != "r":
        raise _NotComputable(f"target is {tgt!r}, not return (r)")
    source = str(p.get("source", ""))
    if source not in ("FLOW", "RET"):
        raise _NotComputable(f"unknown sign source {source!r}")
    k = _req_int(p, "k")
    w = _req_int(p, "w")
    if k == 0:
        raise _NotComputable("k must be non-zero")
    decay = str(p.get("decay", "flat"))
    if decay not in ("flat", "exp"):
        raise _NotComputable(f"unknown decay {decay!r}")
    zone = str(p.get("zone", "UTC"))
    if zone not in ("UTC", "NY", "LON"):
        raise _NotComputable(f"unknown zone {zone!r}")
    try:
        idx = _slot_indices(ts, p.get("slot"), p.get("slot_bar"), zone, p.get("days", "all"))
    except ValueError as e:
        raise _NotComputable(str(e)) from e
    x = np.asarray(flow if source == "FLOW" else r_bp, dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    koff = max(k, 0)
    m = w - koff
    if m <= 0:
        raise _NotComputable(f"response window w - k = {m} <= 0")
    weights = np.ones(m, dtype=float) if decay == "flat" else np.exp(-np.arange(m, dtype=float) / 12.0)
    kk = abs(k)

    def prep(t):
        if k < 0:
            if t - kk < 0:
                return None
            win = x[t - kk : t]
            sign_end = t
        else:
            if t + kk > n:
                return None
            win = x[t : t + kk]
            sign_end = t + kk
        s = float(win.sum())
        if s == 0.0:
            return None
        return (1.0 if s > 0 else -1.0), t + koff, weights, sign_end

    return idx, prep


def _clock_ret_program(item, ts, n, r_bp):
    p = item.get("program")
    if not isinstance(p, dict):
        raise _NotComputable("CLOCK-RET item has no program dict")
    target = p.get("target")
    if target is not None and target != "r":
        raise _NotComputable(f"target is {target!r}, not return (r)")
    kernel = str(p.get("kernel", "PRICE")).upper()
    if kernel == "FLOW":
        raise _NotComputable("targets order flow (kernel FLOW), not return")
    if kernel != "PRICE":
        raise _NotComputable(f"kernel {kernel!r} is not a return kernel")
    T = _req_int(p, "T")
    w = _req_int(p, "w")
    if T < 1 or w < 1:
        raise _NotComputable(f"invalid T={T} or w={w}")
    mode = str(p.get("mode", ""))
    if mode not in ("in", "after"):
        raise _NotComputable(f"unknown mode {mode!r}")
    zone = str(p.get("zone", "UTC"))
    if zone not in ("UTC", "NY", "LON"):
        raise _NotComputable(f"unknown zone {zone!r}")
    shift = 0 if mode == "in" else 1
    try:
        idx = _slot_indices(ts, p.get("slot"), p.get("slot_bar"), zone, "all")
    except ValueError as e:
        raise _NotComputable(str(e)) from e
    weights = np.ones(w, dtype=float)

    def prep(t):
        if t < T:
            return None
        seg = r_bp[t - T : t]
        s = float(np.where(np.isfinite(seg), seg, 0.0).sum())
        if s == 0.0:
            return None
        return (1.0 if s > 0 else -1.0), t + shift, weights, t

    return idx, prep


def _score_firings(idx, prep, n, cut_idx, r_bp, gap_bp=None, force_offset=None, holdout_idx=None):
    search = {0: [], 1: []}
    unseen = {0: [], 1: []}
    u_starts = {0: [], 1: []}
    u_ends = {0: [], 1: []}
    u_bars = {0: [], 1: []}                                # profit of each bar of each trade, before costs
    for t_raw in idx:
        t = int(t_raw)
        info = prep(t)
        if info is None:
            continue
        sign, first, weights, sign_end = info
        m = int(weights.size)
        for off in (0, 1):
            start = first + off
            end = start + m
            if start < 0 or end > n:
                continue
            seg = r_bp[start:end]
            if not np.all(np.isfinite(seg)):
                continue
            if gap_bp is not None:
                if not np.isfinite(gap_bp[start]):
                    continue
                g = float(sign * (np.dot(seg, weights) - weights[0] * gap_bp[start]))
            else:
                g = float(sign * np.dot(seg, weights))
            bars = sign * seg * weights
            if gap_bp is not None:
                bars[0] -= sign * weights[0] * gap_bp[start]
            if t < cut_idx:
                if end <= cut_idx and sign_end <= cut_idx:
                    search[off].append(g)
            elif holdout_idx is None or t >= holdout_idx:
                unseen[off].append(g)
                u_starts[off].append(start)
                u_ends[off].append(end - 1)
                u_bars[off].append(bars)
    means = {}
    for off in (0, 1):
        arr = np.asarray(search[off], dtype=float)
        means[off] = float(arr.mean()) if arr.size else None
    if force_offset is not None:
        best = int(force_offset)
    elif means[1] is not None and (means[0] is None or means[1] > means[0]):
        best = 1
    else:
        best = 0
    return (
        best,
        np.asarray(unseen[best], dtype=float),
        len(search[best]),
        np.asarray(u_starts[best], dtype=np.int64),
        np.asarray(u_ends[best], dtype=np.int64),
        u_bars[best],
    )


def _bootstrap_verdict(g, cost_bp, n_boot=BOOT_N, seed=BOOT_SEED, cost_firing=None, interval="bootstrap", parts=None):
    """Mean trade before and after cost with 95% ranges.

    ``parts``: (day, trade, profit, share) of the parts of the trades, one part for each day or bar. Without it, every trade is one day."""
    blocks.check_method(interval)
    g = np.asarray(g, dtype=float)
    cf = None if cost_firing is None else np.asarray(cost_firing, dtype=float)
    if parts is None:
        m = np.isfinite(g)
        g, cf = g[m], None if cf is None else cf[m]
        parts = np.arange(g.size), np.arange(g.size), g, np.ones(g.size)
    n = int(g.size)
    if n == 0:
        return {
            "n_firings": 0, "gross_bp": None, "net_bp": None, "interval_bp": [None, None],
            "gross_interval_bp": [None, None], "break_even_bp": None, "verdict": "UNDETERMINED",
        }
    net_arr = g - (float(cost_bp) if cf is None else cf)
    gross, net = float(g.mean()), float(net_arr.mean())
    extra = {} if cf is None else {"cost_bp_mean": float(cf.mean()), "cost_bp_min": float(cf.min()), "cost_bp_max": float(cf.max())}
    if interval == "bootstrap":
        r = blocks.trade_range(*parts, float(cost_bp) if cf is None else cf, n_boot, seed)
        (lo, hi), (glo, ghi), extra["block_days"] = r["net"], r["gross"], r["block_days"]
    elif n < 2:
        lo = hi = glo = ghi = None
    elif interval == "t":
        q = float(_scipy_stats.t.ppf(0.975, n - 1))
        (glo, ghi), (lo, hi) = ((float(x.mean() - q * x.std(ddof=1) / np.sqrt(n)), float(x.mean() + q * x.std(ddof=1) / np.sqrt(n)))
                                for x in (g, net_arr))
    else:
        rng = np.random.default_rng(int(seed))
        boot = []
        for i in range(0, int(n_boot), 1000):
            ix = rng.integers(0, n, size=(min(1000, int(n_boot) - i), n))
            boot.append((g[ix].mean(axis=1), net_arr[ix].mean(axis=1)))
        (glo, ghi), (lo, hi) = ([float(v) for v in np.percentile(np.concatenate(b), [2.5, 97.5])] for b in zip(*boot))
    verdict = "UNDETERMINED" if lo is None else "TRADEABLE" if lo > 0 else ("NOT TRADEABLE" if hi < 0 else "UNDETERMINED")
    return {
        "n_firings": n, "gross_bp": gross, "net_bp": net, "interval_bp": [lo, hi],
        "gross_interval_bp": [glo, ghi], "break_even_bp": gross, "verdict": verdict, **extra,
    }


def _n_programs(result, family: str) -> int | None:
    if not isinstance(result, dict):
        return None
    famrec = (result.get("families") or {}).get(family) if isinstance(result.get("families"), dict) else None
    for src in (famrec, result):
        if isinstance(src, dict):
            for key in ("n_programs_searched", "n_programs", "n_candidates", "n_searched"):
                v = src.get(key)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                    return int(v)
    return None


def _base_record(item: dict, cost: float, result: dict, cost_assumption: str = COST_ASSUMPTION) -> dict:
    fam = str(item.get("family", "?"))
    try:
        pattern = api.describe(item)
    except Exception:
        pattern = fam
    return {
        "family": fam, "pattern": pattern, "computable": False, "reason": None, "verdict": None,
        "cost_bp": float(cost), "cost_assumption": cost_assumption,
        "n_programs_searched": _n_programs(result, fam),
    }


def _score_item(
    item, ts, n, cut_idx, r_bp, flow, cost,
    cost_vec=None, gap_bp=None, force_offset=None, fill="close", interval="bootstrap", holdout_idx=None,
):
    fam = str(item.get("family", "?"))
    if fam == "CLOCK-LOC":
        idx, prep = _clock_loc_program(item, ts, n, r_bp)
    elif fam == "CLOCK-SIGNED":
        idx, prep = _clock_signed_program(item, ts, n, r_bp, flow)
    elif fam == "CLOCK-RET":
        idx, prep = _clock_ret_program(item, ts, n, r_bp)
    else:
        raise _NotComputable(f"not computable for this family ({fam}); {_SUPPORTED}")
    best, gross, n_search, starts, ends, bars = _score_firings(
        idx, prep, n, cut_idx, r_bp, gap_bp=gap_bp, force_offset=force_offset, holdout_idx=holdout_idx,
    )
    bar_day = np.unique(ts.normalize().asi8, return_inverse=True)[1]                 # number of the trading day of each bar
    parts = None
    if bars:
        m = np.array([b.size for b in bars])
        trade = np.repeat(np.arange(m.size), m)
        at = np.concatenate([np.arange(a, a + k) for a, k in zip(starts, m)])
        parts = bar_day[at], trade, np.concatenate(bars), 1.0 / m[trade]
    firing_cost = None if cost_vec is None else 0.5 * (cost_vec[starts] + cost_vec[ends]) if starts.size else np.zeros(0)
    stats = _bootstrap_verdict(gross, cost, cost_firing=firing_cost, interval=interval, parts=parts)
    rec = {
        "program": _jsonable(item.get("actor") if item.get("actor") is not None else item.get("program")),
        "computable": True, "reason": None, "align_offset": int(best),
        "n_search_firings": int(n_search), **stats,
        "bootstrap_resamples": BOOT_N, "bootstrap_seed": BOOT_SEED,
    }
    if fill == "open":
        rec["fill"] = "open"
    if force_offset is not None:
        rec["forced_offset"] = int(force_offset)
    if cost_vec is not None:
        rec["cost_bp_kind"] = "per_bar"
    if interval != "bootstrap":
        rec["interval_method"] = interval
    return rec


def _open_prices_array(data, frame_ts: pd.DatetimeIndex, open_prices=None) -> np.ndarray:
    if open_prices is not None:
        if isinstance(open_prices, pd.Series):
            op = open_prices.copy()
            idx = pd.DatetimeIndex(op.index)
            idx = idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC")
            op.index = idx
            return pd.to_numeric(op, errors="coerce").reindex(frame_ts).to_numpy(dtype=float)
        arr = np.asarray(open_prices, dtype=float)
        if arr.shape != (len(frame_ts),):
            raise ValueError(f"open_prices must have length {len(frame_ts)} (the prepared rows)")
        return arr
    raw, _name = _read_any(data)
    cols = {str(c).strip().lower(): c for c in raw.columns}
    ts_c = next((cols[k] for k in TS_NAMES if k in cols), None)
    if "open" not in cols or ts_c is None:
        raise ValueError("fill='open' needs an 'open' column in data or open_prices")
    ts_raw = pd.to_datetime(raw[ts_c], utc=True, errors="coerce")
    s = pd.Series(pd.to_numeric(raw[cols["open"]], errors="coerce").to_numpy(dtype=float), index=pd.DatetimeIndex(ts_raw))
    return s.reindex(frame_ts).to_numpy(dtype=float)


def _align_to_panel(ts_frame: pd.DatetimeIndex | None, arr: np.ndarray | None, ts_panel_sec: np.ndarray) -> np.ndarray | None:
    if arr is None or ts_frame is None:
        return None
    fsec = np.asarray(ts_frame.as_unit("s").asi8, dtype=np.int64)
    pos = np.searchsorted(fsec, ts_panel_sec)
    hit = (pos < fsec.size) & (fsec[np.minimum(pos, fsec.size - 1)] == ts_panel_sec)
    out = np.full(ts_panel_sec.size, np.nan, dtype=float)
    out[hit] = arr[pos[hit]]
    return out


def _tradeable_exact(
    data, result, cost: float, days, holdout_from,
    *, cost_vec=None, gap_bp=None, force_offset=None, interval: str = "bootstrap", frame_ts=None,
) -> list[dict]:
    """Exact rules: profit per trade after cost. The interval draws random blocks of days again (blocks.py)."""
    from .config import EngineConfig
    from .discovery import exact_run

    items = list(result.get("accepted") or [])
    if not items:
        return []
    meta = result.get("world_meta") or {}
    end, hold = pd.Timestamp(meta["end"]), None
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    if holdout_from is not None:
        hold = pd.Timestamp(holdout_from)
        hold = hold.tz_localize("UTC") if hold.tzinfo is None else hold.tz_convert("UTC")
        if hold <= end:
            raise ValueError(
                f"holdout_from ({hold.isoformat()}) must be strictly after the last timestamp the scan used "
                f"(world_meta end {end.isoformat()}): the scan already saw those bars"
            )
    cfg = EngineConfig()
    P = exact_run.level_panel(build_stream(data, days=days, presample_days=cfg.presample_days), cfg)
    start = hold if hold is not None else pd.Timestamp(result.get("search_end"))
    d0 = int(np.searchsorted(np.asarray(P.ts_sec[:: P.bpd]), int(start.timestamp())))
    if d0 >= P.nd:
        raise ValueError(f"holdout_from ({start.isoformat()}) is after the last bar in data: no holdout bars to score")
    cv = _align_to_panel(frame_ts, cost_vec, np.asarray(P.ts_sec, dtype=np.int64))
    gp = _align_to_panel(frame_ts, gap_bp, np.asarray(P.ts_sec, dtype=np.int64))
    assumption = COST_ASSUMPTION_PER_BAR if cv is not None else "round-trip cost of one trade"
    out = []
    for it, x in zip(items, exact_run.trade_items(P, items, cfg, cost, d0, cost_vec=cv, gap_bp=gp, force_offset=force_offset, interval=interval)):
        rec = _base_record(it, cost, result, assumption)
        rec.update({"program": _jsonable(it.get("program")), **_jsonable(x), "bootstrap_resamples": BOOT_N, "bootstrap_seed": BOOT_SEED})
        if cv is not None and rec.get("cost_bp_mean") is not None:
            rec["cost_bp"] = float(rec["cost_bp_mean"])
        if hold is None and rec["computable"]:
            rec["same_window"] = {k: rec.pop(k) for k in _SAME_WINDOW_KEYS if k in rec}
            rec["verdict"], rec["reason"] = "NOT ASSESSED", NO_HOLDOUT_REASON
        elif hold is not None:
            rec["holdout_from"], rec["holdout_to"] = hold.isoformat(), str(pd.Timestamp(int(P.ts_sec[-1]), unit="s", tz="UTC"))
        out.append(rec)
    return out


def tradeable(
    data,
    result,
    cost_bp=10.0,
    days=None,
    fill="close",
    open_prices=None,
    force_offset=None,
    interval="bootstrap",
    selection_note=False,
    holdout_from=None,
    plan_years=None,
):
    """Additive tradeable-edge column for every accepted program in a scan result, scored on a fresh holdout."""
    from .discovery.exact_run import one_table

    one_table(data)
    if fill not in ("close", "open"):
        raise ValueError("fill must be 'close' or 'open'")
    if force_offset is not None and (isinstance(force_offset, bool) or force_offset not in (0, 1)):
        raise ValueError("force_offset must be None, 0 or 1")
    blocks.check_method(interval)
    cost_is_scalar = isinstance(cost_bp, (int, float, np.integer, np.floating)) and not isinstance(cost_bp, bool)
    if cost_is_scalar:
        cost = _cost(cost_bp)
        cost_vec = None
        cost_assumption = COST_ASSUMPTION
    else:
        try:
            cost_vec = np.asarray(cost_bp, dtype=float)
        except (TypeError, ValueError) as e:
            raise ValueError("cost_bp must be a finite number >= 0 or a 1-D vector of those") from e
        cost = None
        cost_assumption = COST_ASSUMPTION_PER_BAR
    if not isinstance(result, dict):
        raise ValueError("result must be the dict returned by scan()")
    hold_ts = None
    if holdout_from is not None:
        try:
            hold_raw = cast(pd.Timestamp, pd.Timestamp(holdout_from))
        except Exception as e:
            raise ValueError("holdout_from must be a timestamp (e.g. '2024-01-01' or a pandas Timestamp)") from e
        if str(hold_raw) == "NaT":
            raise ValueError("holdout_from must be a timestamp (e.g. '2024-01-01' or a pandas Timestamp)")
        hold_ts = hold_raw.tz_localize("UTC") if hold_raw.tzinfo is None else hold_raw.tz_convert("UTC")
        meta = result.get("world_meta")
        end_raw = meta.get("end") if isinstance(meta, dict) else None
        if end_raw is None or str(end_raw) in ("None", ""):
            raise ValueError("result has no world_meta end: cannot check that holdout_from is after the scan window")
        try:
            end_ts = cast(pd.Timestamp, pd.Timestamp(end_raw))
        except Exception as e:
            raise ValueError(f"result world_meta end {end_raw!r} is not a timestamp") from e
        if str(end_ts) == "NaT":
            raise ValueError(f"result world_meta end {end_raw!r} is not a timestamp")
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        if hold_ts <= end_ts:
            raise ValueError(
                f"holdout_from ({hold_ts.isoformat()}) must be strictly after the last timestamp the scan used "
                f"(world_meta end {end_ts.isoformat()}): the scan already saw those bars"
            )
    accepted = list(result.get("accepted") or [])
    if not accepted:
        return []
    if days is None:
        meta = result.get("world_meta")
        if not isinstance(meta, dict):
            meta = {}
        try:
            days = int(meta.get("days", api.DEFAULT_DAYS))
        except (TypeError, ValueError):
            days = api.DEFAULT_DAYS
    frame, _meta = api.prepare(data, days=int(days))
    ts = pd.DatetimeIndex(frame["ts"])
    ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
    n = len(ts)
    holdout_idx = None
    if hold_ts is not None:
        if n == 0 or ts[-1] < hold_ts:
            last_bar = str(ts[-1]) if n else "no bars"
            raise ValueError(
                f"holdout_from ({hold_ts.isoformat()}) is after the last bar in data ({last_bar}): "
                "no holdout bars to score"
            )
        holdout_idx = int(np.flatnonzero(np.asarray(ts >= hold_ts))[0])
    if cost_vec is not None:
        if cost_vec.ndim != 1 or cost_vec.shape[0] != n:
            raise ValueError(f"cost_bp vector must be 1-D with length {n} (the prepared rows)")
        if not np.all(np.isfinite(cost_vec)) or np.any(cost_vec < 0):
            raise ValueError("cost_bp vector must be finite and >= 0")
        cost = float(cost_vec.mean())
    gap_bp = None
    if fill == "open":
        open_arr = _open_prices_array(data, ts, open_prices=open_prices)
        close_arr = frame["close"].to_numpy(float)
        gap_bp = np.full(n, np.nan)
        ok = np.isfinite(open_arr) & (open_arr > 0) & np.isfinite(close_arr) & (close_arr > 0)
        if n > 1:
            pair = ok[1:] & ok[:-1]
            gap = np.full(n - 1, np.nan)
            gap[pair] = (open_arr[1:][pair] / close_arr[:-1][pair] - 1.0) * 1e4
            with np.errstate(divide="ignore", invalid="ignore"):                      # a split is not a gap: the return knows it
                size = (close_arr[1:] / close_arr[:-1]) / (1.0 + frame["ret"].to_numpy(float)[1:])
            split = np.isfinite(size) & (np.abs(np.log(np.where(size > 0, size, 1.0))) > np.log(1.4))
            gap_bp[1:] = np.where(split, ((1.0 + gap / 1e4) / np.where(split, size, 1.0) - 1.0) * 1e4, gap)
        if not np.any(np.isfinite(gap_bp)):
            raise ValueError("fill='open' needs finite positive open and close prices")
    r_bp = frame["ret"].to_numpy(float) * 1e4
    flow = frame["flow"].to_numpy(float)
    se = result.get("search_end")
    cut = None
    if se is not None and str(se) not in ("None", ""):
        cut = pd.Timestamp(se)
        cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
    cut_idx = int(ts.searchsorted(cut, side="left")) if cut is not None else 0
    out = []
    for item in accepted:
        if not isinstance(item, dict):
            out.append({
                "family": "?", "pattern": str(item)[:200], "computable": False,
                "reason": "not computable: accepted item is not a dict", "verdict": None,
                "cost_bp": float(cost), "cost_assumption": cost_assumption,
                "n_programs_searched": None,
            })
            continue
        rec = _base_record(item, cost, result, cost_assumption=cost_assumption)
        if cut is None:
            rec["reason"] = "not computable: scan result has no search_end"
            out.append(rec)
            continue
        if str(item.get("family", "")).startswith("EXACT-"):
            r1 = _tradeable_exact(
                frame, {**result, "accepted": [item]}, float(cost), days, holdout_from,
                cost_vec=cost_vec, gap_bp=gap_bp, force_offset=force_offset, interval=interval, frame_ts=ts,
            )[0]
            out.append(r1)
            continue
        try:
            extra = _score_item(
                item, ts, n, cut_idx, r_bp, flow, cost,
                cost_vec=cost_vec, gap_bp=gap_bp, force_offset=force_offset,
                fill=fill, interval=interval, holdout_idx=holdout_idx,
            )
        except _NotComputable as e:
            rec["reason"] = str(e)
            out.append(rec)
            continue
        rec.update(extra)
        rec["cost_bp"] = float(rec.get("cost_bp_mean", cost)) if cost_vec is not None else float(cost)
        if hold_ts is None:
            rec["same_window"] = {k: rec.pop(k) for k in _SAME_WINDOW_KEYS if k in rec}
            rec["verdict"] = "NOT ASSESSED"
            rec["reason"] = NO_HOLDOUT_REASON
        else:
            rec["holdout_from"] = hold_ts.isoformat()
            rec["holdout_to"] = ts[-1].isoformat()
        out.append(rec)
    if plan_years is not None:
        from . import repeat

        for rec in out:
            lo, hi = rec.get("interval_bp") or (None, None)
            if hold_ts is None or lo is None or rec.get("verdict") is None:
                continue
            rec["strict"] = repeat.strict(rec["net_bp"], lo, hi, (ts[-1] - hold_ts).total_seconds() / 86_400 / repeat.YEAR, float(plan_years))
            if rec["verdict"] == "TRADEABLE" and not rec["strict"]["passes"]:
                rec["verdict"] = "UNDETERMINED"
    if selection_note:
        note = "same_window_as_engine_acceptance" if hold_ts is None else "fresh_holdout_after_scan_window"
        for rec in out:
            rec.setdefault("selection", note)
    return out

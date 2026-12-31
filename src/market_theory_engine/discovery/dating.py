"""Segment-selective acceptance and the start/stop dater.

Features:
  - Pandas 2/3 safe UTC epoch day indexing (via stream.to_epoch_sec).
  - Single-change CUSUM + two-change transient burst detection.
  - Autocorrelation-safe circular 5-day block permutation when |lag-1 autocorr| > 0.15.
  - Bootstrap 90% CI on change-point day index.
  - Fixed 6-window segment bank [0,1], [0,1/2], [1/2,1], [0,1/3], [1/3,2/3], [2/3,1]
    with max_{actors, seg in BANK} taken INSIDE every rotation null draw so family-wise
    false-accept rate stays strictly calibrated to alpha_f.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..config import EngineConfig
from ..stream import MarketStream
from . import families, fitting, nulls
from .program import Program, bar_scores

MIN_SEG = 20
HALF = 0.5              # a start or stop leaves at most this share of the strength on the weaker side
N_PERM = 400
SEGMENT_BANK: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (0.0, 0.5),
    (0.5, 1.0),
    (0.0, 1.0 / 3.0),
    (1.0 / 3.0, 2.0 / 3.0),
    (2.0 / 3.0, 1.0),
)


def decide(dates: list[dict | None], alpha: float) -> list[dict | None]:
    """Which rules really start or stop? Two conditions. (1) Holm correction: with many dated rules the smallest p value is small
    by luck; ``p`` stays, ``p_adjusted`` decides. (2) The rule works on one side only: the weaker side has at most ``HALF`` of the
    strength of the other side. A rule that works all the time with a slightly different strength gets ``strength_changed``."""
    have = sorted((d for d in dates if d and d.get("p") is not None), key=lambda d: d["p"])
    top = 0.0
    for i, d in enumerate(have):
        top = max(top, min(1.0, d["p"] * (len(have) - i)))
        weak, strong = sorted((d["mean_before"], d["mean_after"]), key=abs)
        one_side = weak * np.sign(strong) <= HALF * abs(strong)
        d.update(p_adjusted=top, rules_dated=len(have), declared=bool(top <= alpha and one_side), strength_changed=bool(top <= alpha and not one_side))
    return dates


def _permute_series(u: np.ndarray, rng: np.random.Generator, block_len: int = 1) -> np.ndarray:
    n = u.size
    if block_len <= 1 or n <= 2 * block_len:
        return rng.permutation(u)
    nb = n // block_len
    rem = n - nb * block_len
    blocks = [u[i * block_len : (i + 1) * block_len] for i in range(nb)]
    if rem > 0:
        blocks.append(u[nb * block_len :])
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def _cusum_stat(x: np.ndarray) -> tuple[float, int]:
    n = x.size
    sd = float(np.std(x))
    if sd <= 0.0 or n < 2 * MIN_SEG + 1:
        return 0.0, MIN_SEG
    c = np.cumsum(x - float(np.mean(x)))
    t = np.abs(c) / (sd * math.sqrt(float(n)))
    t[: MIN_SEG - 1] = 0.0
    t[n - MIN_SEG :] = 0.0
    j = int(np.argmax(t))
    return float(t[j]), j + 1


def _burst_stat(x: np.ndarray) -> tuple[float, int, int]:
    """Two-change transient burst statistic: max_{a,b} |sum_{a..b}(x - mean)| / (sd * sqrt(n))."""
    n = x.size
    sd = float(np.std(x))
    if sd <= 0.0 or n < 3 * MIN_SEG:
        return 0.0, 0, n
    xc = x - float(np.mean(x))
    cs = np.r_[0.0, np.cumsum(xc)]
    # Downsample endpoints to stride 5 for speed while keeping exact day resolution near peak
    step = 1 if n <= 250 else 5
    pts = np.arange(MIN_SEG, n - MIN_SEG + 1, step)
    best_t, best_a, best_b = 0.0, MIN_SEG, n - MIN_SEG
    denom = sd * math.sqrt(float(n))
    for i in range(pts.size):
        a = int(pts[i])
        b_arr = pts[pts >= a + MIN_SEG]
        if b_arr.size == 0:
            break
        diff = np.abs(cs[b_arr] - cs[a]) / denom
        j = int(np.argmax(diff))
        if diff[j] > best_t:
            best_t = float(diff[j])
            best_a, best_b = a, int(b_arr[j])
    return best_t, best_a, best_b


def _change_day(x: np.ndarray) -> int:
    """Number of days before the change: the maximum likelihood day for one step in the mean. The plain cumulative sum of
    ``_cusum_stat`` is a good test, but its largest value is pulled to the middle of the data, so it gives a wrong date."""
    n = x.size
    k = np.arange(1, n)
    c = np.abs(np.cumsum(x - float(np.mean(x)))[:-1]) / np.sqrt(k * (n - k.astype(np.float64)))
    c[: MIN_SEG - 1] = 0.0
    c[n - MIN_SEG :] = 0.0
    return int(np.argmax(c)) + 1


def cusum_date(
    u: np.ndarray,
    rng_seed: int = 7,
    n_perm: int = N_PERM,
    check_burst: bool = False,
) -> dict | None:
    """Single-change CUSUM + optional transient burst test with autocorrelation-safe block permutation."""
    x = np.asarray(u, dtype=np.float64)
    n = x.size
    if n < 2 * MIN_SEG + 1:
        return None
    # Detect autocorrelation -> circular 5-day block permutation when |r1| > 0.15
    xc = x - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    r1 = float(np.dot(xc[:-1], xc[1:]) / denom) if denom > 0.0 else 0.0
    block_len = 5 if abs(r1) > 0.15 else 1

    obs_1, _ = _cusum_stat(x)
    k1 = _change_day(x)
    rng = np.random.default_rng(int(rng_seed))
    ge1 = 0
    for _ in range(int(n_perm)):
        if _cusum_stat(_permute_series(x, rng, block_len))[0] >= obs_1:
            ge1 += 1
    p1 = (1.0 + float(ge1)) / (1.0 + float(n_perm))

    # a rule with a negative effect has a negative score while it works: compare sizes
    direction = "starts" if abs(float(np.mean(x[k1:]))) > abs(float(np.mean(x[:k1]))) else "stops"
    k_use, obs_use, p_use = k1, obs_1, p1
    burst_info = None

    if check_burst and n >= 3 * MIN_SEG:
        obs_b, ba, bb = _burst_stat(x)
        # Prefer burst only when it beats single-change CUSUM meaningfully (margin 0.25)
        if obs_b > obs_1 + 0.25:
            rng_b = np.random.default_rng(int(rng_seed) + 101)
            geb = 0
            for _ in range(int(n_perm)):
                if _burst_stat(_permute_series(x, rng_b, block_len))[0] >= obs_b:
                    geb += 1
            pb = (1.0 + float(geb)) / (1.0 + float(n_perm))
            pb_adj = min(1.0, 2.0 * pb)
            if pb_adj < p1:
                direction = "burst"
                k_use, obs_use, p_use = ba, obs_b, pb_adj
                burst_info = (ba, bb)

    # Bootstrap 90% CI on change-point index (residual resampling around step mean)
    rng_ci = np.random.default_rng(int(rng_seed) + 202)
    if burst_info is None:
        m0, m1 = float(np.mean(x[:k1])), float(np.mean(x[k1:]))
        fit_m = np.r_[np.full(k1, m0), np.full(n - k1, m1)]
        res = x - fit_m
        ks_boot = []
        for _ in range(200):
            xb = fit_m + _permute_series(res, rng_ci, block_len)
            ks_boot.append(_change_day(xb))
        ci90 = [int(np.quantile(ks_boot, 0.05)), int(np.quantile(ks_boot, 0.95))]
    else:
        ci90 = [int(burst_info[0]), int(burst_info[1])]

    return {
        "k": int(k_use),
        "T": float(obs_use),
        "p": float(p_use),
        "direction": direction,
        "mean_before": float(np.mean(x[:k_use])),
        "mean_after": float(np.mean(x[k_use:])),
        "r1": float(r1),
        "block_len": int(block_len),
        "ci90_idx": ci90,
        "burst_idx": list(burst_info) if burst_info is not None else None,
    }


def date_program(
    s: MarketStream,
    zr: np.ndarray,
    zf: np.ndarray,
    prog: Program | dict,
    alpha: float = 0.02,
    n_perm: int = N_PERM,
    seed: int = 7,
    cond_set: tuple[str, ...] = (
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
        "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI",
    ),
    check_burst: bool = False,
) -> dict | None:
    """Date one accepted or candidate program over the full stream."""
    sc = bar_scores(s, zr, zf, prog, cond_set=cond_set)
    if sc is None:
        return None
    m = np.isfinite(sc)
    if int(m.sum()) < 50:
        return None
    day = s.day_index
    d_min = int(day.min())
    ud = pd.Series(sc[m]).groupby(day[m]).sum()
    res = cusum_date(ud.to_numpy(dtype=np.float64), rng_seed=seed, n_perm=n_perm, check_burst=check_burst)
    if res is None:
        return None
    k = res["k"]
    first = int(ud.index[0])
    dday = int(ud.index[min(k, ud.size - 1)])
    date_str = str(pd.to_datetime(dday * 86_400, unit="s", utc=True).date())
    lo_d = int(ud.index[min(max(0, res["ci90_idx"][0]), ud.size - 1)]) - d_min
    hi_d = int(ud.index[min(max(0, res["ci90_idx"][1]), ud.size - 1)]) - d_min
    return {
        "declared": bool(res["p"] <= float(alpha)),
        "date": date_str,
        "day_index": int(dday - d_min),
        "direction": res["direction"],
        "p": res["p"],
        "T": res["T"],
        "mean_before": res["mean_before"],
        "mean_after": res["mean_after"],
        "n_days": int(ud.size),
        "first_day_index": int(first - d_min),
        "ci90_days": [lo_d, hi_d],
        "r1": res["r1"],
        "block_len": res["block_len"],
        "burst_days": (
            [int(ud.index[min(res["burst_idx"][0], ud.size - 1)]) - d_min,
             int(ud.index[min(res["burst_idx"][1], ud.size - 1)]) - d_min]
            if res["burst_idx"] is not None else None
        ),
    }


def segment_scan_clock(
    s: MarketStream,
    base_r: dict,
    cfg: EngineConfig,
    segments: tuple[tuple[float, float], ...] = SEGMENT_BANK,
    min_seg_days: int = 90,
    seed_rot: int = 89_200_000,
    alpha_family: float | None = None,
    tail_gpd: dict | None = None,
    clocks_override: list[tuple[str, np.ndarray]] | None = None,
    use_hier_prior: bool = True,
    target: str = "r",
) -> dict:
    """Segment-selective clock acceptance over a pre-registered fixed segment bank.

    Takes max_{actors, seg in BANK} INSIDE every rotation null draw so multiplicity across
    the 6 segments cannot inflate the false-accept rate. Supports target='r' and target='f'.
    """
    if clocks_override is not None:
        clocks = clocks_override
    else:
        daily = families.daily_clocks(s)
        clocks = daily + families.cond_clocks(s, daily, ("Wkday",))
    if not clocks:
        return {"accepted": [], "segments_used": [], "note": "no clocks"}
    s_use = s if target == "r" else MarketStream(**{**s.__dict__, "r": np.asarray(s.f, dtype=np.float64)})
    ctx = families.DailyContext(s_use, base_r, clocks)
    acts = ctx.actors()
    if not acts:
        return {"accepted": [], "segments_used": [], "note": "no actors"}

    # Build valid segments over scored bars (each segment >= min_seg_days)
    sc_idx = np.flatnonzero(ctx.scored)
    if sc_idx.size == 0:
        return {"accepted": [], "segments_used": [], "note": "no scored bars"}
    s_lo, s_hi = int(sc_idx[0]), int(sc_idx[-1]) + 1
    span = s_hi - s_lo
    seg_bounds: list[tuple[float, float, int, int]] = []
    for f0, f1 in segments:
        a = s_lo + int(round(f0 * span))
        b = s_lo + int(round(f1 * span))
        d_cnt = int(np.unique(s.day_index[a:b][ctx.scored[a:b]]).size)
        if d_cnt >= int(min_seg_days):
            seg_bounds.append((f0, f1, a, b))
    if not seg_bounds:
        seg_bounds = [(0.0, 1.0, s_lo, s_hi)]

    seg_pen = math.log2(float(len(seg_bounds)))
    adj = None
    if use_hier_prior:
        cb, _ = families.hier_clock_prior_bits(ctx.names, target=target)
        adj = np.array([cb[ctx.clock_idx[a[0]]] for a in acts], dtype=np.float64)

    def _max_over_bank(z_u: np.ndarray, r_u: np.ndarray) -> tuple[float, int, tuple[float, float, int, int]]:
        best_val = -np.inf
        best_i = 0
        best_seg = seg_bounds[0]
        for sb in seg_bounds:
            g = ctx.fast_clock_screen(z_u, r_u, bar_lo=sb[2], bar_hi=sb[3], adj=adj) - seg_pen
            i = int(np.argmax(g))
            if g[i] > best_val:
                best_val = float(g[i])
                best_i = i
                best_seg = sb
        return best_val, best_i, best_seg

    obs_val, obs_i, obs_seg = _max_over_bank(ctx.z, ctx.r)
    # Exact prequential MAP check on segment winner [obs_seg[2], obs_seg[3]) before null draws
    ex_seg = -1e9
    if obs_val > 0.0:
        cols = ctx.actor_cols(acts[obs_i])
        lo_b, hi_b = int(obs_seg[2]), int(obs_seg[3])
        loc = [(c[1][(c[1] >= lo_b) & (c[1] < hi_b)], c[2][(c[1] >= lo_b) & (c[1] < hi_b)]) for c in cols if c[0] == "loc"]
        sc = [(c[1][(c[1] >= lo_b) & (c[1] < hi_b)], c[2][(c[1] >= lo_b) & (c[1] < hi_b)]) for c in cols if c[0] == "scale"]
        lsg = [c[3] for c in cols if c[0] == "loc"] or None
        fr = fitting.fit(ctx.z, ctx.nu, ctx.blk, loc_cols=loc, scale_cols=sc, loc_signs=lsg, prior_n0=cfg.prior_n0, min_past=cfg.fit_min_past)
        ex_seg = float(fr.total - ctx.l_struct - seg_pen + (adj[obs_i] if adj is not None else 0.0))

    a_f = float(alpha_family if alpha_family is not None else float(cfg.alpha) / 2.0)
    tg = tail_gpd if tail_gpd is not None else {"frac": 0.1, "n0": 250}
    obs_run = obs_val if (obs_val > 0.0 and ex_seg > 0.0) else -1e9

    vals_n, taus, ks, drawn, nplan, dec = nulls.run_sequential(
        {"SEG": obs_run},
        lambda j: {"SEG": _max_over_bank(*ctx.rotate(seed_rot + j))[0]},
        a_f, tail_gpd=tg, need_positive=True,
    )
    tau = float(taus["SEG"])
    acc_flag = bool(obs_val > tau and obs_val > 0.0 and ex_seg > 0.0)
    nm = vals_n["SEG"]
    p_v = dec["SEG"].get("p_tail") if dec["SEG"].get("p_tail") is not None else float((1.0 + np.sum(nm >= obs_val)) / (1.0 + nm.size)) if nm.size else 1.0
    accepted = []
    if acc_flag:
        act = acts[obs_i]
        fam = "CLOCK-FLOC" if target == "f" else ("CLOCK-VOL" if act[1] == "VOL" else "CLOCK-LOC")
        accepted.append({
            "family": fam,
            "actor": list(act),
            "clock": act[0],
            "S": float(obs_val),
            "G": float(obs_val),
            "G_exact": float(ex_seg),
            "p": float(p_v),
            "segment": [obs_seg[0], obs_seg[1]],
            "segment_bars": [int(obs_seg[2]), int(obs_seg[3])],
        })
    return {
        "alpha_family": a_f,
        "tau": tau,
        "n_null": int(nm.size),
        "decision": dec["SEG"],
        "segments_used": [[sb[0], sb[1], sb[2], sb[3]] for sb in seg_bounds],
        "obs_max": float(obs_val),
        "obs_exact": float(ex_seg) if ex_seg > -1e8 else None,
        "obs_actor": list(acts[obs_i]),
        "obs_segment": [obs_seg[0], obs_seg[1]],
        "accepted": accepted,
    }

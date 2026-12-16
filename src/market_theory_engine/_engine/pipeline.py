"""The world pipeline: the engine configuration that runs on one single-instrument world.

Input: parquet with ts (UTC, 5-min bar start), close, ret, flow, volume, oi. Rows may be missing (the next row's ret
then spans the gap); oi may be constant.
Stream: complete UTC days, 288 bars per day; r = 1e4 * ret on bars whose previous 5-min bar exists (a return
spanning a gap is NOT coded); f = flow (the perp definition (2 taker_buy - volume) / volume); o =
1e4 * (oi_t - oi_{t-1}) / oi_{t-1} (all NaN if oi is constant); calendar-month blocks for the clock families
(weekly blocks inside the pool family, as actors_pooled); the first PRESAMPLE_DAYS days are pre-sample.
Baseline: per factor (r and f) the ladder B0 / B1 / B1L / B1W of background_ladder; B* = the shortest code.
Families (each with its own null; family-wise level ALPHA per world split equally over the families):
  CLOCK-LOC  actors_daily DailyContext, daily UTC clocks (+ weekly Mon-Fri if cfg weekly), PRICE+/- and REVERSAL
             kernels; statistic A: tau = the (1 - alpha_f) quantile of the location family maximum over N_ROT
             rotations; sequential acceptance (<= MAX_STEPS) with refit (the accepted actor's fitted effect is
             removed: fitting.adjusted_z), the same tau at every step; accepted iff S > tau and S > 0.
  CLOCK-VOL  the same with the VOL kernel only (VOL and location never share a family maximum).
  FLOW-STATE actors_pooled family on a one-member pool (flow / price / drawdown trigger features x levels x
             PRICE / FLOW kernels), thresholds only after MIN_HIST_DAYS of history (shortened from 180 days for
             273-day worlds); best actor; P-trig null (whole-day shifts 7..90 days, N_PTRIG, early stop at 2
             exceedances); accepted iff p <= alpha_f AND G > 0 AND I > 0 vs the information-matched rival R AND
             I+ > 0 vs the tail-resolving rival R+ AND p_state <= 0.01 (state_null, 200 replicates).
Output: findings dict: per family the accepted programs with clock time / trigger, kernel, windows, G and p, plus
the 5 best candidates; 'nothing found' when a family accepts nothing."""
import math
import pathlib
import time

import numpy as np
import pandas as pd

from . import actors_daily
from . import actors_threshold
from . import actors_pooled
from . import background_ladder
from . import state_null

from . import actor_columns
from . import fitting
from . import rival
from . import rival_plus

CFG = {"alpha": 0.01, "n_rot": 1000, "max_steps": 5, "weekly": False, "n_ptrig": 300, "ptrig_stop": 2,
       "min_hist_days": 60, "presample_days": 20, "n_state": 200, "seed_rot": 89_000_000, "seed_ptrig": 89_500_000,
       "seed_state": 4242, "families": ("CLOCK-LOC", "CLOCK-VOL", "FLOW-STATE"),
       "n_null_x": 500, "n_null_statex": 500, "seed_x": 89_700_000, "flow_min_hist_days": 20}
V1_FAMILIES = ("CLOCK-LOC", "CLOCK-VOL", "FLOW-STATE", "PERIODIC", "STATE-X")
L_R = 1.0 + math.log2(9)


# ---------------------------------------------------------------- stream
# zones of the local-time clocks and of the DST-aware background. Tokyo (UTC+9, no DST) has the
# same 5-min bins as UTC shifted by a constant, so its clocks ARE the UTC clocks (no separate zone needed).
ZONES = {"NY": "America/New_York", "LON": "Europe/London"}


def _local_tod(grid, tz):
    loc = grid.tz_convert(tz)
    return np.asarray(loc.hour * 12 + loc.minute // 5, np.int64)


def load_world(path, presample_days=20):
    df = pd.read_parquet(path)
    ts = pd.DatetimeIndex(df["ts"]).tz_convert("UTC") if pd.DatetimeIndex(df["ts"]).tz is not None \
        else pd.DatetimeIndex(df["ts"]).tz_localize("UTC")
    df.index = ts
    d0, d1 = ts.min().normalize(), ts.max().normalize()
    if ts.max() < d1 + pd.Timedelta(hours=23, minutes=55):
        d1 = d1 - pd.Timedelta(days=1)                        # keep complete UTC days only
    grid = pd.date_range(d0, d1 + pd.Timedelta(hours=23, minutes=55), freq="5min", tz="UTC")
    b = df.reindex(grid)
    valid = b["close"].notna().to_numpy()
    # the world keeps its 5-minute TIME grid (clocks, days, zones stay in real time);
    # data with a coarser native bar (15 min, 1 h, 4 h, 1 d) sit on their own grid slots, the slots between are
    # empty. A return counts when the PREVIOUS VALID bar is exactly one native bar earlier (5-minute data: the
    # previous grid slot, i.e. the old rule unchanged). Native bar = the median spacing of the input rows.
    step = int(round(float(np.median(np.diff(ts.asi8))) / 300e9)) if len(ts) > 2 else 1
    step = max(1, step)
    if step == 1:
        prev = np.r_[False, valid[:-1]]
    else:
        iv = np.where(valid, np.arange(valid.size), -1)
        last = np.maximum.accumulate(np.r_[-1, iv[:-1]])
        prev = valid & (last >= 0) & (np.arange(valid.size) - last == step)
    r = np.where(valid & prev, 1e4 * b["ret"].to_numpy(float), np.nan)
    f = np.where(valid, b["flow"].to_numpy(float), np.nan)
    oi = b["oi"].to_numpy(float)
    oi_var = bool(np.nanstd(oi) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        oprev = pd.Series(oi).ffill().shift(1).to_numpy() if step > 1 else np.r_[np.nan, oi[:-1]]
        o = np.where(valid & prev & oi_var, 1e4 * (oi - oprev) / oprev, np.nan)
    month = (grid.year - grid.year[0]) * 12 + grid.month
    return {"instrument": pathlib.Path(path).stem, "ts": grid, "r": r, "f": f, "o": o, "valid": valid,
            "close": b["close"].to_numpy(float), "volume": b["volume"].to_numpy(float), "oi": oi,
            "block": np.asarray(month, np.int64), "presample": np.asarray(grid < d0 + pd.Timedelta(days=presample_days)),
            "tod": np.asarray(grid.hour * 12 + grid.minute // 5, np.int64), "dow": np.asarray(grid.dayofweek, np.int64),
            # local-time 5-min bins of the zones of the documented schedules (DST-aware)
            "tod_UTC": np.asarray(grid.hour * 12 + grid.minute // 5, np.int64),
            **{f"tod_{z}": _local_tod(grid, tz) for z, tz in ZONES.items()},
            "local_date": np.asarray(grid.normalize().tz_localize(None).values.astype("datetime64[D]")),
            # optional declared calendar column (0/1 per bar); None when the world has none
            "caldays": (b["caldays"].to_numpy(float) if "caldays" in b.columns else None),
            "settle": np.zeros(grid.size, bool), "oi_varies": oi_var, "bar_steps": step,
            # no flow column at all -> returns-only background (stream S-C) and no flow families
            "has_flow": bool(np.isfinite(f).any())}


def bstar_member(s, fac, name):
    """ one named B* member on the FULL s (used by run_worlds._full for held-out scoring). 'NAME@ZONE' = the same member with its intraday season on the ZONE's local-time bins (DST-aware
    background); 'NAME' = UTC bins (as before)."""
    if "@" in name:
        name, zone = name.split("@")
        if zone != "UTC":
            s = dict(s, tod=s[f"tod_{zone}"])
    if name not in ("B1MT", "B1MTL"):
        raise ValueError(f"unknown background member {name}")
    from . import background_models
    stream = "S-B" if s.get("has_flow", True) else "S-C"       # returns only: no flow term, no flow lags
    Fa = background_models.factor_arrays(s, stream, fac, min_win=12, long_ret=name.endswith("L"))
    return background_models.run_b1m(Fa, daytype=True, tgas=True), Fa


def empty_grid(s):
    """Grids of a factor that is not coded (the flow factor of a stream without flow): all NaN."""
    n = len(s["ts"])
    return {key: np.full(n, np.nan) for key in ("z", "nu", "mu", "sig")}


def ladder(s, force):
    """B* per factor (S-B: r with the f term, and f). Returns ({factor: name}, {factor: bits}, bstar grids).
    b1lw: add member B1LW (B1L location + B1W weekday/weekend scale) for 24/7 streams; default off.
    force: use ONE named member (e.g. 'B1M', background_models) for both factors."""
    best, bits, grids = {}, {}, {}
    if force:                                     # 'A|B': per factor the member with the shorter prequential code
        names = force.split("|")                  # 'A|B@zones' -> every member x {UTC, NY, LON} seasons
        if names[-1].endswith("@zones"):
            names[-1] = names[-1][:-6]
            names = [f"{n}@{z}" for n in names for z in ("UTC", *ZONES)]
        for fac in ("r", "f"):                   # (honest selection: prequential bits penalise over-fitting)
            if fac == "f" and not s.get("has_flow", True):
                best[fac], bits[fac], grids[fac] = "none", {}, empty_grid(s)
                continue
            cand = {}
            for name in names:
                m, Fa = bstar_member(s, fac, name)
                cand[name] = (float(background_ladder.code_length(m, Fa)[0]), m, Fa)
            pick = min(cand, key=lambda k: cand[k][0])
            best[fac] = pick
            bits[fac] = {k: v[0] for k, v in cand.items()}
            m, Fa = cand[pick][1], cand[pick][2]
            grids[fac] = {key: np.asarray(background_ladder.to_grid(m, Fa, key)) for key in ("z", "nu", "mu", "sig")}
        return best, bits, grids
    raise ValueError("a background member list is required")


# ---------------------------------------------------------------- clock families
def _family_S(g, acts, kind):
    sel = np.array([(a[1] == "VOL") == (kind == "CLOCK-VOL") for a in acts])
    clocks = sorted({a[0] for a in acts})
    cid = np.array([clocks.index(a[0]) for a in acts], dtype=np.int64)
    S = np.full(max(1, len(clocks)), -np.inf)
    if sel.size:
        np.maximum.at(S, cid[sel], g[sel])
    return S, clocks, sel, cid


COND = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "MS", "D15", "ME")
# weekday-SUBSET conditions (search AND null, charged through the clock code): Mon-Thu, Tue-Thu,
# Mon+Fri, Mon-Fri, and GOTOBI (Tokyo settlement days: the 5th, 10th, 15th, 20th, 25th and the last day of the month,
# moved to the previous weekday when they fall on Sat / Sun).
COND_EXT = COND[:7] + ("MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI")
# GENERIC day-mask grammar: every PAIR of weekdays (Mon..Fri; 'MonFri' already above), month-end
# 'ME', and each weekday OR month-end ('Fri|ME'). Charged like every subset clock (WKSUBSET type of the library code).
_WD = ("Mon", "Tue", "Wed", "Thu", "Fri")
COND_PAIRS = tuple(a + b for i, a in enumerate(_WD) for b in _WD[i + 1:] if a + b != "MonFri")
COND_ME = ("ME",) + tuple(f"{d}|ME" for d in _WD)
COND_EXT_PAIRS = COND_EXT + COND_PAIRS + COND_ME


def mask_days(name):
    """ weekdays covered by a mask name (None = all days / not a weekday mask)."""
    if name in ("all", None):
        return None
    fixed = {"MonThu": {"Mon", "Tue", "Wed", "Thu"}, "TueThu": {"Tue", "Wed", "Thu"}, "Wkday": set(_WD),
             "GOTOBI": set(), "ME": set(), "MS": set(), "D15": set()}
    if name in fixed:
        return fixed[name]
    base = name.split("|")[0]
    return {base[i:i + 3] for i in range(0, len(base), 3)}
WL_K = {"CLOCK-LOC": 18, "CLOCK-VOL": 3, "PERIODIC": 9, "STATE-X": 150}      # classes per family


def _gotobi(ts):
    """ Tokyo gotobi settlement days on the UTC grid: 5/10/15/20/25/month-end, weekend -> previous Friday."""
    days = pd.DatetimeIndex(ts.normalize().unique())
    target = set()
    for d in days:
        last = (d + pd.offsets.MonthEnd(0)).day
        if d.day in (5, 10, 15, 20, 25) or d.day == last:
            t = d
            while t.dayofweek >= 5:
                t -= pd.Timedelta(days=1)
            target.add(t)
    return np.asarray(ts.normalize().isin(list(target)))


def cond_clocks(s, daily, conds=COND):
    """ MULTI-CLOCK programs: every daily clock time AND a calendar condition (weekday incl. weekend for 24/7
    worlds; MS = first day of month; D15 = the 15th; ME = last day of month), one actor = both clocks at once
    (event calculus: the actor ticks only when both hold). Names f'{cond}@HH:MM'."""
    ts = s["ts"]
    dow = np.asarray(ts.dayofweek)
    dom = np.asarray(ts.day)
    me = np.asarray(ts.is_month_end) | np.asarray((ts + pd.Timedelta(days=1)).day == 1)
    masks = {c: dow == i for i, c in enumerate(COND[:7])}
    masks.update({"MS": dom == 1, "D15": dom == 15, "ME": me})
    masks.update({"MonThu": dow <= 3, "TueThu": (dow >= 1) & (dow <= 3), "MonFri": (dow == 0) | (dow == 4),
                  "Wkday": dow <= 4, "GOTOBI": _gotobi(ts)})
    for c in conds:                                    # weekday pairs and weekday-or-month-end
        if c in masks:
            continue
        if c.endswith("|ME"):
            masks[c] = masks[c[:3]] | me
        elif len(c) == 6 and c[:3] in _WD and c[3:] in _WD:
            masks[c] = masks[c[:3]] | masks[c[3:]]
    out = []
    for name, m in daily:
        if not name.startswith("DAILY_"):              # conditions only on the UTC daily clocks (unique names)
            continue
        hhmm = name.split("_", 1)[1]
        for c in conds:
            out.append((f"{c}@{hhmm}", np.asarray(m, bool) & masks[c]))
    return out


SCHED_META = {}                                   # last schedule-prior record


def clock_families(s, base_r, cfg):
    """ cfg 'tail_gpd_clock': the GPD tail p (sequential_null) for the two CLOCK families only (their null
    draw costs about 2 s each with the full clock menu); every other family keeps its full sequential null."""
    from . import sequential_null
    keep = sequential_null.TAIL
    if cfg.get("tail_gpd_clock"):
        sequential_null.TAIL = cfg["tail_gpd_clock"]
    try:
        return _clock_families(s, base_r, cfg)
    finally:
        sequential_null.TAIL = keep


def _clock_families(s, base_r, cfg):
    from . import clock_grammar
    clocks = clock_grammar.clock_menu(s, cfg.get("cond_set", COND_EXT))
    ctx = actors_daily.DailyContext(s, base_r, clocks)
    acts = ctx.actors()
    if not acts:                                      # no clock traded on enough days: nothing to search
        return {k: {"accepted": [], "steps": [], "note": "no clocks"} for k in ("CLOCK-LOC", "CLOCK-VOL")
                if k in cfg["families"]}
    adj = np.zeros(len(acts))
    if cfg.get("hier_prior"):                        # type-level hierarchical library code
        from . import priors
        hp = cfg["hier_prior"]
        pri = priors.HierClassPrior(pathlib.Path(__file__).resolve().parents[1] / "data" / "documented_schedules.json",
                                hp["corpus"])
        cb, meta = pri.adj_bits(ctx.names, cfg.get("clock_target", "r"))
        ci = {c: i for i, c in enumerate(ctx.names)}
        adj = adj + np.array([cb[ci[a[0]]] for a in acts])
        SCHED_META.clear()
        SCHED_META.update(meta)
    _search = ctx.search

    def search(z=None, r=None):
        return _search(z, r) + adj
    ctx.search = search
    kinds = [k for k in ("CLOCK-LOC", "CLOCK-VOL") if k in cfg["families"]]
    nfam = int(cfg.get("n_fam", len(cfg["families"])))      # the flow clock family keeps the run's family count
    a_f = cfg["alpha"] / nfam
    nullmax = {k: [] for k in kinds}
    seqd = None
    if kinds:
        from . import sequential_null
        g_obs = ctx.search()
        obs = {k: float(_family_S(g_obs, acts, k)[0].max()) for k in kinds}

        def _draw(j):
            g = ctx.search(*ctx.rotate(cfg["seed_rot"] + j))
            return {k: float(_family_S(g, acts, k)[0].max()) for k in kinds}
        vals, taus, ks, drawn, nplan = sequential_null.run(obs, _draw, a_f, need_positive=True)
        nullmax = {k: list(vals[k]) for k in kinds}
        seqd = {"tau": taus, "k": ks, "drawn": drawn, "planned": nplan}
    out = {}
    for k in kinds:
        nm = np.array(nullmax[k])
        tau = seqd["tau"][k]
        z, r = ctx.z.copy(), ctx.r.copy()
        removed, steps = set(), []
        for _ in range(cfg["max_steps"]):
            g = ctx.search(z, r)
            S, cl, sel, cid = _family_S(g, acts, k)
            for c in removed:
                S[cl.index(c)] = -np.inf
            ci = int(np.argmax(S))
            i = int(np.argmax(np.where(sel & (cid == ci), g, -np.inf)))
            ok = bool(S[ci] > tau and S[ci] > 0)
            rec = {"clock": cl[ci], "actor": list(acts[i]), "S": float(S[ci]), "accepted": ok,
                   "p_first_step_null": float((1 + np.sum(nm >= S[ci])) / (1 + nm.size))}
            steps.append(rec)
            if not ok:
                break
            view = type("V", (), {})()
            view.__dict__.update(ctx.__dict__)
            view.z, view.r = z, r
            cols = actor_columns.daily_candidates(view, [acts[i]])[0]["cols"]["r"]
            loc = [(c[1], c[2]) for c in cols if c[0] == "loc"]
            sc = [(c[1], c[2]) for c in cols if c[0] == "scale"]
            fr = fitting.fit(z, ctx.nu, ctx.blk, loc_cols=loc, scale_cols=sc,
                       loc_signs=[c[3] for c in cols if c[0] == "loc"] or None)
            z = fitting.adjusted_z(z, fr)
            r = np.where(ctx.scored, ctx.mu + ctx.sig * z, ctx.r)
            removed.add(cl[ci])
        g0 = ctx.search()
        S0, cl0, _, _ = _family_S(g0, acts, k)
        if seqd:
            out.setdefault("_seqnull", seqd)
        out[k] = {"alpha_family": a_f, "tau": tau, "n_null": int(nm.size), "null_max": [round(float(x), 4) for x in nm], "steps": steps,
                  "accepted": [x for x in steps if x["accepted"]],
                  "top5_clocks": [[cl0[int(c)], float(S0[c])] for c in np.argsort(-S0)[:5]]}
    return out


# ---------------------------------------------------------------- flow-state family (one-member pool)
class _Pool(actors_pooled.PoolContext):
    need_bars = 60 * 288

    def _thresholds(self, c, src):
        feats, thr = super()._thresholds(c, src)
        past = np.array([int(np.sum(c.blk < b)) for b in range(self.nblk)])
        thr = thr.copy()
        thr[..., past < self.need_bars, :] = np.nan
        return feats, thr


def _per_factor(pc, actor):
    f, w, sd, k, kernel, wp = actor
    fi = actors_threshold.FEATURES.index(f) * len(actors_threshold.WINDOWS) + actors_threshold.WINDOWS.index(w)
    lvl = k if sd == "upper" else len(actors_pooled.QS) + k
    sign = 1 if kernel.endswith("+") else -1
    fm, rm = [], []
    for _, c in pc.members:
        feats, thr = pc._thresholds(c, None)
        bars, _ = actors_threshold.episodes(feats[fi], np.r_[np.nan, thr[fi, :, lvl]], sd == "upper", c.blk, c.valid, wp)
        bars = np.unique(bars)
        bins = rival.decile_bins(c.feats[fi], c.blk, pc.nblk)
        one = np.ones(bars.size)
        if kernel.startswith("FLOW"):
            fm.append({"z": c.zf, "nu": c.nuf, "blk": c.blk, "bins": bins, "cols": [("loc", bars, one, sign)]})
            rm.append({"z": c.zr, "nu": c.nur, "blk": c.blk, "bins": bins, "cols": [("loc", bars, one, 0)]})
        else:
            rm.append({"z": c.zr, "nu": c.nur, "blk": c.blk, "bins": bins, "cols": [("loc", bars, one, sign)]})
    out = {"r": (rm, [0] if kernel.startswith("FLOW") else [sign])}
    if fm:
        out["f"] = (fm, [sign])
    return out, fi


def flow_family(s, grids, cfg):
    bstar = {"f": {k: grids["f"][k] for k in ("z", "nu", "sig")}, "r": {k: grids["r"][k] for k in ("z", "nu")}}
    _Pool.need_bars = int(cfg.get("flow_min_hist_days", cfg["min_hist_days"])) * 288   # 60-day burn-in ate
    pc = _Pool([(s["instrument"], s, bstar)])            # the 80-day search span (gain ~0 -> G ~ -22)
    acts = actors_pooled.actors()
    g = pc.search()
    i = int(np.argmax(g))
    a = acts[i]
    a_f = cfg["alpha"] / len(cfg["families"])
    k = n = 0
    from . import sequential_null
    n_plan = sequential_null.n_max(a_f) if g[i] > 0 else 0         # G <= 0 cannot pass (pass_p needs G > 0): no null
    k_stop = sequential_null.k_allowed(a_f, sequential_null.n_max(a_f)) + 1
    tail = sequential_null.TAIL
    n_run = min(n_plan, int(tail["n0"])) if tail else n_plan     # GPD tail p after n0 rounds
    nulls = []
    for j in range(n_run):
        sh = int(np.random.default_rng(cfg["seed_ptrig"] + j).integers(7, 91))
        mx = float(pc.search(sh).max())
        nulls.append(mx)
        k += int(mx >= g[i])
        n += 1
        if k >= k_stop:
            break
    p = (1 + k) / (1 + n) if k < k_stop else f">={(1 + k) / (1 + n):.4f} (early stop)"
    if tail and k < k_stop and n_run < n_plan and n == n_run:
        p = sequential_null.gpd_p(nulls, float(g[i]), float(tail["frac"]))
        sequential_null.LAST["FLOW-STATE"] = {"mode": "gpd", "n0": n, "k": k, "p_tail": p}
    if n_plan == 0:
        p = "not computed: observed G <= 0"
    rec = {"best": list(a), "G": float(g[i]), "ptrig": {"k": k, "n": n, "p": p}, "alpha_family": a_f,
           "top5": [[list(acts[int(j)]), float(g[j])] for j in np.argsort(-g)[:5]]}
    pass_p = isinstance(p, float) and p <= a_f and g[i] > 0
    if pass_p:
        pf, fi = _per_factor(pc, a)
        hi = rival.h_and_i(pf, actors_pooled.L_STRUCT_SINGLE, L_R, pc.nblk)
        rp = rival_plus.i_plus(pc, fi, pf, actors_pooled.L_STRUCT_SINGLE, L_R)
        st = state_null.state_null(pc, tuple(a), cfg["n_state"], seed=cfg["seed_state"])
        rec.update({"I_R": hi["I"], "I_Rplus": rp["I_plus"], "p_state": st["p_state"]})
        rec["accepted"] = bool(hi["I"] > 0 and rp["I_plus"] > 0 and st["p_state"] <= 0.01)
    else:
        rec["accepted"] = False
    return rec


# ---------------------------------------------------------------- one world
def run_world(path, cfg=None):
    cfg = dict(CFG, **(cfg or {}))
    t0 = time.time()
    fitting.PRIOR_N0 = float(cfg.get("prior_n0", 0.0))       # process-wide; 0 = the plain prior
    fitting.MIN_PAST = int(cfg.get("fit_min_past", 0))       # cold-start burn-in; 0 = off
    from . import sequential_null
    sequential_null.TAIL = cfg.get("tail_gpd")
    sequential_null.LAST.clear()
    s = load_world(path, cfg["presample_days"])
    if not s.get("has_flow", True):                      # returns only: the flow families have nothing to model
        cfg["families"] = [f for f in cfg["families"] if f not in ("CLOCK-FLOC", "FLOW-STATE")]
    best, bits, grids = ladder(s, force=cfg["bstar_force"])
    tmark = [time.time()]
    fsec = {"ladder": round(tmark[0] - t0, 1)}

    def _mark(name):                                    # seconds per family
        now = time.time()
        fsec[name] = round(now - tmark[0], 1)
        tmark[0] = now
    res = {"world": s["instrument"], "n_bars": int(s["r"].size), "coded_r": int(np.isfinite(s["r"]).sum()),
           "oi_varies": s["oi_varies"], "B_star": best, "ladder_bits": bits, "config": dict(cfg), "families": {}}
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    if any(f.startswith("CLOCK") for f in cfg["families"]):
        res["families"].update(clock_families(s, base_r, cfg))
        if SCHED_META:
            res["schedule_prior"] = dict(SCHED_META)
        _mark("CLOCK")
    if "CLOCK-FLOC" in cfg["families"]:                 # direct flow-at-clock program CLOCK -> LOC(f):
        base_f = {k: grids["f"][k] for k in ("z", "nu", "mu", "sig")}   # the clock family on the FLOW factor
        s_f = dict(s, r=np.asarray(s["f"], float))     # (kernels PRICE+/- = flow level shift, REVERSAL, VOL = scale)
        fr_ = clock_families(s_f, base_f, dict(cfg, n_fam=len(cfg["families"]), clock_target="f", families=tuple(
            "CLOCK-LOC" if f == "CLOCK-FLOC" else f for f in cfg["families"] if f not in ("CLOCK-LOC", "CLOCK-VOL"))))
        res["families"]["CLOCK-FLOC"] = fr_.get("CLOCK-LOC", {"accepted": []})
        if "_seqnull" in fr_:
            res["families"]["_seqnull_f"] = fr_["_seqnull"]
        _mark("CLOCK-FLOC")
    if "FLOW-STATE" in cfg["families"]:
        res["families"]["FLOW-STATE"] = flow_family(s, grids, cfg)
        _mark("FLOW-STATE")
    if "DATED" in cfg["families"]:                      # dated / calendar-conditioned clocks
        from . import family_dated
        clocks_d = actors_daily.daily_clocks(s)                   # the SAME clock set as clock_families; accepted
        if cfg.get("cond") or cfg.get("auto") == "clock":   # CLOCK actors are removed first (as for CLOCK-RET)
            clocks_d = clocks_d + cond_clocks(s, actors_daily.daily_clocks(s), tuple(cfg.get("cond_set", COND[:7])))
        ctx_d = actors_daily.DailyContext(s, base_r, clocks_d)
        z_d = ctx_d.z.copy()
        for x in res["families"].get("CLOCK-LOC", {}).get("accepted", []) + \
                res["families"].get("CLOCK-VOL", {}).get("accepted", []):
            cols = actor_columns.daily_candidates(ctx_d, [tuple(x["actor"])])[0]["cols"]["r"]
            fr_d = fitting.fit(z_d, ctx_d.nu, ctx_d.blk,
                         loc_cols=[(c[1], c[2]) for c in cols if c[0] == "loc"],
                         scale_cols=[(c[1], c[2]) for c in cols if c[0] == "scale"],
                         loc_signs=[c[3] for c in cols if c[0] == "loc"] or None)
            z_d = fitting.adjusted_z(z_d, fr_d)
        res["families"]["DATED"] = family_dated.dated_family(s, z_d, ctx_d.nu, ctx_d.blk, ctx_d.valid, cfg)
        _mark("DATED")
    if any(f in cfg["families"] for f in ("PERIODIC", "STATE-X", "CROSS", "LEVEL", "DENSE", "CLOCK-RET")):
        from . import family_periodic_state
        clocks = actors_daily.daily_clocks(s)                    # the SAME clock set as clock_families: an accepted weekday
        if cfg.get("cond") or cfg.get("auto") == "clock":   # clock 'Fri@15:00' needs the weekday masks in cond_set
            clocks = clocks + cond_clocks(s, actors_daily.daily_clocks(s), tuple(cfg.get("cond_set", COND[:7])))
        ctx = actors_daily.DailyContext(s, base_r, clocks)
        z = ctx.z.copy()
        for x in res["families"].get("CLOCK-LOC", {}).get("accepted", []) + \
                res["families"].get("CLOCK-VOL", {}).get("accepted", []):
            cols = actor_columns.daily_candidates(ctx, [tuple(x["actor"])])[0]["cols"]["r"]
            fr = fitting.fit(z, ctx.nu, ctx.blk, loc_cols=[(c[1], c[2]) for c in cols if c[0] == "loc"],
                       scale_cols=[(c[1], c[2]) for c in cols if c[0] == "scale"],
                       loc_signs=[c[3] for c in cols if c[0] == "loc"] or None)
            z = fitting.adjusted_z(z, fr)                      # what is LEFT after the accepted clock actors
        zf = np.asarray(grids["f"]["z"], np.float64).copy()
        nuf = np.asarray(grids["f"]["nu"], np.float64)
        if "PERIODIC" in cfg["families"]:
            rot = (ctx.bpd, ctx.rot[0], ctx.rot[1], ctx.min_day)
            res["families"]["PERIODIC"], z, zf = family_periodic_state.periodic_family(z, ctx.nu, zf, nuf, ctx.blk, ctx.valid,
                                                                     ctx.scored, rot, cfg)
        if "STATE-X" in cfg["families"]:                 # on what is left after clock + periodic actors
            _mark("PERIODIC+ctx")
            res["families"]["STATE-X"] = family_periodic_state.statex_family(s, z, ctx.nu, zf, nuf, ctx.blk, ctx.nblk, ctx.valid, cfg)
            _mark("STATE-X")
        if "CLOCK-RET" in cfg["families"]:             # clock x sign of trailing return
            from . import family_clock_return
            res["families"]["CLOCK-RET"] = family_clock_return.clockret_family(s, z, ctx.nu, zf, nuf, ctx.blk, ctx.valid, cfg)
            _mark("CLOCK-RET")
    if cfg.get("oov") and not cfg.get("oov_stage"):     # propose-distill-verify family (direct pipeline runs)
        from . import family_oov
        res["families"]["OOV"] = family_oov.oov_family(s, grids, cfg)
        _mark("OOV")
    acc = []
    for fam, v in res["families"].items():
        if fam in ("CLOCK-LOC", "CLOCK-VOL", "PERIODIC", "CLOCK-FLOC"):   # (not CLOCK-RET: one record, below)
            acc += [{"family": fam, **x} for x in v["accepted"]]
        elif fam == "STATE-X" and v.get("accepted"):
            acc.append({"family": fam, "program": v["best"], "I": v["I_exact"], "p": v["p"]})
        elif fam == "FLOW-STATE" and v.get("accepted"):
            acc.append({"family": fam, "program": v["best"], "G": v["G"], "p": v["ptrig"]["p"]})
        elif fam == "CLOCK-RET" and v.get("accepted"):
            acc.append({"family": fam, "program": v["best"], "G": v["G_exact"], "p": v["p"]})
        elif fam == "DATED" and v.get("accepted"):
            acc.append({"family": fam, "program": v["best"], "G": v["I_exact"], "p": v["p"]})
        elif fam == "OOV" and v.get("accepted"):
            acc += [{"family": fam, "program": x["program"], "G": x["G_search"], "p": None}
                    for x in v.get("accepted_list", [])]
    _mark("retire+collect")
    res["family_sec"] = fsec
    res["null_decisions"] = dict(sequential_null.LAST)
    res["accepted"] = acc
    res["finding"] = "nothing found" if not acc else f"{len(acc)} accepted program(s)"
    res["sec"] = round(time.time() - t0, 1)
    return res

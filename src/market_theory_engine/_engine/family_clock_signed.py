"""CLOCK-SIGNED. At a fixed daily slot, the price continues in the direction of the window's own opening flow
(or return).

Program = (slot HH:MM, sign source FLOW | RET, k in {1, 2, 3}, window w in {6, 12, 24, 36}, decay flat | exp(-j/12)).
At slot bar p: sign = sign(sum x[p .. p+k-1]) (bars INSIDE the window - pre-window flow is not a sign source); the
location column (return factor r) on bars p+k .. p+w-1 = sign x decay(j), j = 0 .. w-k-1. Bar t's value uses bars
< t only.

RIVAL (mandatory): the same signed continuation at EVERY bar - for each source and k: the sign of the previous k
bars at every bar, plus its 12- and 36-bar moving averages (continuation over the next bars) - fitted on the generic
background; the slot program is screened on the rival's residual and scored as gain OVER the rival, so a
continuation that holds at all hours (long-memory flow + impact) is background, not a clock mechanism.
SCREEN: score^2 / (2 info) - parameter cost - L_struct over all 288 slots. NULL: whole-day shift of the sign series
(the slot response paired with another day's opening sign, 7-60 days away), sequential (sequential_null).
EXACT FIRST: the best program refitted jointly with the rival; accept iff screen beats the null at alpha_family
AND screen > 0 AND exact > 0.
Grid: window w also 4; DAY MASK of the slot in {all, Mon-Fri, Mon, Tue, Wed, Thu, Fri, Sat, Sun} (9 masks; a
program fires only on slot bars of its mask's days); L_struct = 1 + log2(n_programs) + log2(9). The null re-runs the
same masked search on each whole-day-shifted sign series. RIVAL_DT: every rival column is split by day type
(Mon-Fri | Sat | Sun), so a generic continuation that differs by day type is background. NULL_ROT: null =
per-UTC-day independent circular ROTATION of the time-of-day labels (pairing of the opening sign and its own
continuation kept, day of week kept; only the clock position is scrambled), same masked max search."""
import math

import numpy as np

from . import fitting
from . import family_periodic_state

V2 = True
SOURCES = ("FLOW", "RET")
# TRAILING sign sources: k < 0 means sign(sum x over the |k| bars BEFORE the slot) and the effect starts AT the slot.
# The every-bar rival keeps the positive k only.
KS = (1, 2, 3, -72, -144, -288)
KPOS = tuple(k for k in KS if k > 0)
WS = (4, 6, 12, 24, 36)
DECAYS = ("flat", "exp")
DAY = 288
# day masks: every day, Mon-Fri, each weekday, and every PAIR of weekdays (charged through log2(#masks))
_WD = ("Mon", "Tue", "Wed", "Thu", "Fri")
DAYMASKS = (("all", "Mon-Fri", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
            + tuple(a + b for i, a in enumerate(_WD) for b in _WD[i + 1:]))
# the signed continuation is also searched on the FLOW factor; each target runs at alpha / 2 and pays 1 more
# structure bit; the program records 'target'
FLOW_TGT = True
RIVAL_DT = True
NULL_ROT = True


def day_index(s):
    """UTC calendar day number per bar (0 = first day)."""
    import pandas as pd
    d = np.asarray(pd.DatetimeIndex(pd.to_datetime(np.asarray(s["ts"]), utc=True)).asi8 // (86_400 * 10 ** 9), np.int64)
    return d - d.min()


def n_programs():
    """programs per day mask"""
    return DAY * len(SOURCES) * len(KS) * len(WS) * len(DECAYS)


def l_struct_bits():
    return 1.0 + math.log2(n_programs()) + math.log2(len(DAYMASKS))


def day_of_week(s):
    """0 = Monday .. 6 = Sunday, per bar (UTC), from s['ts']."""
    import pandas as pd
    return np.asarray(pd.DatetimeIndex(pd.to_datetime(np.asarray(s["ts"]), utc=True)).dayofweek, np.int64)


def mask_days(mask):
    if mask == "all":
        return np.ones(7, bool)
    if mask == "Mon-Fri":
        return np.arange(7) < 5
    days = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    if mask in days:
        return np.arange(7) == days.index(mask)
    return np.isin(np.arange(7), [days.index(mask[i:i + 3]) for i in range(0, len(mask), 3)])   # weekday pair


def _x(s, src):
    v = np.asarray(s["f"] if src == "FLOW" else s["r"], float)
    return np.where(np.isfinite(v), v, 0.0)


def koff(k):
    """ bars between the slot and the first scored bar: k (opening sign) or 0 (trailing sign, k < 0)."""
    return max(int(k), 0)


def open_sign(x, k):
    """sgn[p] = sign(sum x[p .. p+k-1]) (the window's own opening bars; known at bar p+k-1). k < 0: sign(sum x[p-|k| .. p-1]) (trailing, known before the slot)."""
    if k < 0:
        return prev_sign(x, -k)
    n = x.size
    c = np.r_[0.0, np.cumsum(x)]
    hi = np.minimum(np.arange(n) + k, n)
    return np.sign(c[hi] - c[np.arange(n)])


def prev_sign(x, k):
    """every-bar rival: sign(sum x[t-k .. t-1]) (bars < t)."""
    n = x.size
    c = np.r_[0.0, np.cumsum(x)]
    out = np.zeros(n)
    t = np.arange(k, n)
    out[k:] = np.sign(c[t] - c[t - k])
    return out


def _ma_past(a, w):
    """mean of a over bars t-w+1 .. t (a itself is causal for bar t)."""
    c = np.r_[0.0, np.cumsum(a)]
    n = a.size
    lo = np.maximum(np.arange(n) + 1 - w, 0)
    return (c[np.arange(n) + 1] - c[lo]) / w


def rival_cols(s, idx):
    cols = []
    for src in SOURCES:
        x = _x(s, src)
        for k in KPOS:
            ps = prev_sign(x, k)
            cols.append((idx, ps[idx]))
        p1 = prev_sign(x, 1)
        for w in (12, 36):
            cols.append((idx, _ma_past(p1, w)[idx]))
    if RIVAL_DT:                                        # cfg6b: rival split by day type (Mon-Fri | Sat | Sun)
        dw = day_of_week(s)[idx]
        dt = np.where(dw < 5, 0, dw - 4)
        cols = [(i, v * (dt == g)) for (i, v) in cols for g in range(3) if np.any(dt == g)]
    return cols


def _decay(dec, m):
    j = np.arange(m, dtype=float)
    return np.ones(m) if dec == "flat" else np.exp(-j / 12.0)


def _wsum(a, k, w, dw):
    """out[p] = sum_j dw[j] * a[p+k+j], j = 0 .. w-k-1 (0 beyond the end)."""
    n = a.size
    pad = np.r_[a, np.zeros(w)]
    out = np.zeros(n)
    for j in range(w - k):
        out += dw[j] * pad[k + j:k + j + n]
    return out


def best(A, signs, tod, ok_slot, l_struct, shift_days=0):
    top = (-np.inf, None)
    for (src, k), x in signs.items():
        xs = np.roll(x, shift_days * DAY) if shift_days else x
        for w in WS:
            for dec in DECAYS:
                dw = _decay(dec, w - koff(k))
                ps = _wsum(A["psi"] * A["ok"], koff(k), w, dw)
                inf = _wsum(A["inf"] * A["ok"], koff(k), w, dw ** 2)
                sm = np.bincount(tod[ok_slot], (xs * ps)[ok_slot], DAY)
                im = np.bincount(tod[ok_slot], inf[ok_slot], DAY)
                g = np.where(im > 0, sm * sm / (2.0 * np.maximum(im, 1e-12)) / math.log(2.0) - 0.5 * np.log2(1.0 + im), 0.0)
                g = g - l_struct
                j = int(np.argmax(g))
                if g[j] > top[0]:
                    top = (float(g[j]), {"slot_bar": j, "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}", "kernel": "PRICE", "source": src,
                                         "k": k, "w": w, "decay": dec})
    return top


def prep_v2(A, tod, ok_slot, dow):
    """Null-invariant parts of the screen (psi / info window sums; info per day x slot), computed once."""
    key = (dow * DAY + tod)[ok_slot]
    parts = {}
    for k in KS:
        for w in WS:
            for dec in DECAYS:
                dw = _decay(dec, w - koff(k))
                ps = _wsum(A["psi"] * A["ok"], koff(k), w, dw)[ok_slot]
                inf = _wsum(A["inf"] * A["ok"], koff(k), w, dw ** 2)[ok_slot]
                im7 = np.bincount(key, inf, 7 * DAY).reshape(7, DAY)
                parts[(k, w, dec)] = (ps, np.stack([im7[mask_days(m)].sum(0) for m in DAYMASKS]), inf)
    return {"key": key, "ok": ok_slot, "parts": parts, "md": np.stack([mask_days(m) for m in DAYMASKS]).astype(float),
            "dow": dow[ok_slot], "tod": tod[ok_slot]}


def best_v2(P, signs, l_struct, shift_days=0, rot=None):
    """Screen over day masks: best (slot, day mask, source, k, w, decay) by the same formula as best().
    rot: per-bar circular offset of the time-of-day label (one offset per UTC day); info re-binned."""
    top = (-np.inf, None)
    key = P["key"] if rot is None else P["dow"] * DAY + (P["tod"] + rot) % DAY
    for (src, k), x in signs.items():
        xs = (np.roll(x, shift_days * DAY) if shift_days else x)[P["ok"]]
        for w in WS:
            for dec in DECAYS:
                ps, im, inf = P["parts"][(k, w, dec)]
                if rot is not None:
                    im = P["md"] @ np.bincount(key, inf, 7 * DAY).reshape(7, DAY)
                sm7 = np.bincount(key, xs * ps, 7 * DAY).reshape(7, DAY)
                sm = P["md"] @ sm7
                g = np.where(im > 0, sm * sm / (2.0 * np.maximum(im, 1e-12)) / math.log(2.0) - 0.5 * np.log2(1.0 + im), 0.0)
                g = g - l_struct
                mi, j = np.unravel_index(int(np.argmax(g)), g.shape)
                if g[mi, j] > top[0]:
                    top = (float(g[mi, j]), {"slot_bar": int(j), "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}", "kernel": "PRICE",
                                             "source": src, "k": k, "w": w, "decay": dec, "days": DAYMASKS[mi]})
    return top


def program_cols(prog, s, tod, n, shift_days=0):
    x = open_sign(_x(s, prog["source"]), prog["k"])
    if shift_days:
        x = np.roll(x, shift_days * DAY)
    k, w = koff(prog["k"]), prog["w"]                 # trailing sign (k < 0): the effect starts at the slot
    dw = _decay(prog["decay"], w - k)
    bars, vals = [], []
    slots = tod == prog["slot_bar"]
    if prog.get("days", "all") != "all":                 # day mask (the slot bar's own UTC weekday)
        slots &= mask_days(prog["days"])[day_of_week(s)]
    for q in np.flatnonzero(slots):
        if x[q] == 0:
            continue
        for j in range(w - k):
            b = q + k + j
            if b < n:
                bars.append(b)
                vals.append(x[q] * dw[j])
    return np.asarray(bars, np.int64), np.asarray(vals, float)


def tod_of(s, prog):
    """ the 5-min bins of the program's zone ('zone' NY / LON = DST-aware local time; absent / UTC = UTC)."""
    z = (prog or {}).get("zone", "UTC")
    return np.asarray(s["tod"] if z == "UTC" else s[f"tod_{z}"], np.int64)


def _fits(prog, s, z, nu, blk, shift_days=0):
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = rival_cols(s, idx)
    tod = tod_of(s, prog)
    bars, vals = program_cols(prog, s, tod, z.size, shift_days)
    base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc))
    full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals)], loc_signs=[0] * (len(rc) + 1))
    return base, full


def exact(prog, s, z, nu, blk, l_struct):
    base, full = _fits(prog, s, z, nu, blk)
    return full.total - base.total - l_struct


def clocksigned_family(s, zr, nur, blk, valid, cfg, zf=None, nuf=None):
    """ with CS_FLOWTGT and a flow residual zf: search both targets at alpha / 2 each (+1 structure bit) and
    return the accepted one with the larger exact gain (else the larger screen)."""
    if not (FLOW_TGT and zf is not None):
        return _cs_family(s, zr, nur, blk, valid, cfg)
    c2 = dict(cfg, alpha=cfg["alpha"] / 2.0, _cs_extra_bits=1.0)
    rr = _cs_family(s, zr, nur, blk, valid, c2)
    rf = _cs_family(s, zf, nuf, blk, valid, c2, target="f")
    recs = [rr, rf]
    acc = [r for r in recs if r["accepted"]]
    pick = dict(max(acc, key=lambda r: r["G_exact"]) if acc else
                max(recs, key=lambda r: -1e18 if r["G_screen"] is None else r["G_screen"]))
    pick["targets"] = {"r": {k: rr.get(k) for k in ("G_screen", "tau", "accepted")},
                       "f": {k: rf.get(k) for k in ("G_screen", "tau", "accepted")}}
    return pick


def _cs_family(s, zr, nur, blk, valid, cfg, target="r"):
    """ cfg 'cs_zones' (e.g. ['UTC', 'NY', 'LON']): the family is searched in every zone's local time; each
    zone's sequential null runs at alpha_family / #zones and its structure code pays log2(#zones) more bits; the
    accepted (or best) zone is returned with prog['zone']."""
    zones = list(cfg.get("cs_zones") or ["UTC"])
    if zones == ["UTC"]:
        return _cs_one(s, zr, nur, blk, valid, cfg, "UTC", 1, target)
    recs = [_cs_one(s, zr, nur, blk, valid, cfg, z, len(zones), target) for z in zones]
    acc = [r for r in recs if r["accepted"]]
    pick = max(acc, key=lambda r: r["G_exact"]) if acc else max(recs, key=lambda r: -1e18 if r["G_screen"] is None
                                                                 else r["G_screen"])
    pick = dict(pick)
    pick["zones"] = {z: {"G_screen": r["G_screen"], "tau": r["tau"], "accepted": r["accepted"]}
                     for z, r in zip(zones, recs, strict=True)}
    return pick


def _cs_one(s, zr, nur, blk, valid, cfg, zone, n_zones, target="r"):
    from . import sequential_null
    nur = np.where(np.isfinite(nur), nur, 5.0)
    tod = tod_of(s, {"zone": zone})
    idx = np.flatnonzero(np.isfinite(zr) & (blk >= 0))
    fr = fitting.fit(zr, nur, blk, loc_cols=rival_cols(s, idx), loc_signs=[0] * len(rival_cols(s, idx)))
    zres = fitting.adjusted_z(zr, fr)
    A = family_periodic_state.screen_arrays(zres, nur)
    signs = {(src, k): open_sign(_x(s, src), k) for src in SOURCES for k in KS}
    ok_slot = np.asarray(valid, bool) & (blk >= 0) & (np.arange(tod.size) >= DAY)
    a_f = cfg["alpha"] / (len(cfg["families"]) + 1) / n_zones
    rng = np.random.default_rng(cfg.get("seed_x", 89_700_000) + 23)
    if V2:                                              # weekday masks, w = 4 grid
        l_struct = l_struct_bits() + math.log2(n_zones) + float(cfg.get("_cs_extra_bits", 0.0))
        P = prep_v2(A, tod, ok_slot, day_of_week(s))
        val, prog = best_v2(P, signs, l_struct)
        if NULL_ROT:                                    # per-day rotation of the clock labels
            dix = day_index(s)[ok_slot]
            nd = int(dix.max()) + 1 if dix.size else 1

            def _draw(j):
                return {"C": best_v2(P, signs, l_struct, rot=rng.integers(0, DAY, nd)[dix])[0]}
        else:
            def _draw(j):
                return {"C": best_v2(P, signs, l_struct, int(rng.integers(7, 61)))[0]}
    else:
        l_struct = 1.0 + math.log2(n_programs())
        val, prog = best(A, signs, tod, ok_slot, l_struct)

        def _draw(j):
            return {"C": best(A, signs, tod, ok_slot, l_struct, int(rng.integers(7, 61)))[0]}
    if prog is not None and zone != "UTC":
        prog = dict(prog, zone=zone)
    if prog is not None and target != "r":
        prog = dict(prog, target=target)
    ex = exact(prog, s, zr, nur, blk, l_struct) if prog is not None else None
    obs = val if (ex is not None and ex > 0) else -1e9            # EXACT FIRST
    vals, taus, ks, drawn, nplan = sequential_null.run({"C": obs}, _draw, a_f, need_positive=True)
    tau = taus["C"]
    acc = bool(prog is not None and val > tau and val > 0 and ex is not None and ex > 0)
    return {"alpha_family": a_f, "tau": tau, "n_null": int(vals["C"].size), "n_planned": nplan, "k": ks["C"],
            "l_struct": l_struct, "best": prog, "G_screen": val, "G_exact": ex, "accepted": acc}


def heldout_gains(s, grids, prog, n, shift_days=0):
    """per-bar held-out gain (bits) of the program OVER its every-bar rival (prequential fits; return factor)."""
    blk = np.where(s["presample"], -1, s["block"] - s["block"][~s["presample"]].min()).astype(np.int64)
    fac = (prog or {}).get("target", "r")              # flow-target programs are scored on the flow factor
    z = np.asarray(grids[fac]["z"], float)
    nu = np.where(np.isfinite(grids[fac]["nu"]), grids[fac]["nu"], 5.0)
    base, full = _fits(prog, s, z, nu, blk, shift_days)
    return full.bar_gains(n) - base.bar_gains(n)


def episode_bars(s, prog):
    tod = tod_of(s, prog)
    return program_cols(prog, s, tod, tod.size)[0]

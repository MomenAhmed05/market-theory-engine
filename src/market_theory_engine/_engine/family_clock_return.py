"""Clock-return vocabulary family: at a fixed daily clock slot, flow / price move with the SIGN of the trailing
return (leveraged-ETF and index rebalancing; Cheng & Madhavan 2009).

Program = (slot HH:MM, trailing window T in {72, 288} bars, kernel FLOW | PRICE, window 'in' w in {1, 2, 6} bars
from the slot bar or 'after' w in {6, 24} bars from the next bar). Column value = sign of the return over the T
bars BEFORE the slot bar (known in advance).

RIVAL (generic use of the same information): the same trailing-return sign at EVERY bar, for both T, fitted once on
r and on f (prequential); the slot program is screened on the rival's residual, so a momentum / contrarian relation
that holds at all hours is background, not a clock mechanism.
SCREEN: score^2 / (2 info) - parameter cost - L_struct (the screen in family_periodic_state), vectorised over all
288 slots. NULL: whole-day shift of the sign series (the slot's response is paired with the trailing return of
another day, 7-60 days away); sequential, reachable (sequential_null). EXACT: the best program is refitted jointly
with the rival (fitting); accept iff screen beats the null at alpha_family AND screen > 0 AND exact > 0."""
import math

import numpy as np

from . import fitting
from . import family_periodic_state

TS = (72, 288)
# the rival = trailing return over 12 / 72 / 288 bars at every bar, both as sign and as standardised value (the
# generic use of the same information). A trend-flow relation (flow follows the trailing ~12-bar return at all
# hours) would otherwise leak into one clock slot because the rival held only the 72 / 288-bar signs.
RIVAL_TS = (12, 72, 288)
MODES = (("in", 1), ("in", 2), ("in", 6), ("after", 6), ("after", 24))
KERNELS = ("FLOW", "PRICE")


def trailing_sign(r, T):
    r0 = np.where(np.isfinite(r), r, 0.0)
    c = np.r_[0.0, np.cumsum(r0)]
    n = r0.size
    out = np.zeros(n)
    t = np.arange(T, n)
    out[T:] = np.sign(c[t] - c[t - T])                    # bars t-T .. t-1
    return out


def n_programs():
    return 288 * len(TS) * len(KERNELS) * len(MODES)


def _win_sums(a, w, shift):
    """sum of a over bars p+shift .. p+shift+w-1, for every p (0 beyond the end)."""
    n = a.size
    c = np.r_[0.0, np.cumsum(a)]
    lo = np.clip(np.arange(n) + shift, 0, n)
    hi = np.clip(np.arange(n) + shift + w, 0, n)
    return c[hi] - c[lo]


def trailing_value(r, T):
    r0 = np.where(np.isfinite(r), r, 0.0)
    c = np.r_[0.0, np.cumsum(r0)]
    n = r0.size
    out = np.zeros(n)
    t = np.arange(T, n)
    out[T:] = c[t] - c[t - T]
    sd = np.std(out[T:]) + 1e-12
    return out / sd


def rival_cols(s, idx):
    cols = []
    for T in RIVAL_TS:
        cols.append((idx, trailing_sign(s["r"], T)[idx]))
        cols.append((idx, trailing_value(s["r"], T)[idx]))
    return cols


def _rival(z, nu, blk, s):
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    cols = rival_cols(s, idx)
    fr = fitting.fit(z, nu, blk, loc_cols=cols, loc_signs=[0] * len(cols))
    return cols, fitting.adjusted_z(z, fr)


def _stats(A, x, tod, w, shift, ok_slot, l_struct):
    """screen value per slot (288,) for sign series x (aligned at the slot bar p)."""
    ps = _win_sums(A["psi"] * A["ok"], w, shift)
    inf = _win_sums(A["inf"] * A["ok"], w, shift)
    s = np.bincount(tod[ok_slot], (x * ps)[ok_slot], 288)
    i = np.bincount(tod[ok_slot], inf[ok_slot], 288)
    g = np.where(i > 0, s * s / (2.0 * np.maximum(i, 1e-12)) / math.log(2.0) - 0.5 * np.log2(1.0 + i), 0.0)
    return g - l_struct


def best(Ar, Af, sgn, tod, ok_slot, l_struct, shift_days=0):
    top = (-np.inf, None)
    for T, x in sgn.items():
        xs = np.roll(x, shift_days * 288) if shift_days else x
        for ker in KERNELS:
            A = Af if ker == "FLOW" else Ar
            for mode, w in MODES:
                g = _stats(A, xs, tod, w, 0 if mode == "in" else 1, ok_slot, l_struct)
                j = int(np.argmax(g))
                if g[j] > top[0]:
                    top = (float(g[j]), {"slot_bar": j, "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}", "T": T,
                                         "kernel": ker, "mode": mode, "w": w})
    return top


def program_cols(prog, sgn, tod, n):
    x = sgn[prog["T"]]
    p = np.flatnonzero(tod == prog["slot_bar"])
    shift = 0 if prog["mode"] == "in" else 1
    bars, vals = [], []
    for q in p:
        for k in range(prog["w"]):
            b = q + shift + k
            if b < n:
                bars.append(b)
                vals.append(x[q])
    bars, vals = np.asarray(bars, np.int64), np.asarray(vals, float)
    keep = vals != 0
    return bars[keep], vals[keep]


def exact(prog, s, zr, nur, zf, nuf, blk, sgn, tod, l_struct):
    z, nu = (zf, nuf) if prog["kernel"] == "FLOW" else (zr, nur)
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = rival_cols(s, idx)
    bars, vals = program_cols(prog, sgn, tod, z.size)
    base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc)).total
    full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals)], loc_signs=[0] * (len(rc) + 1)).total
    return full - base - l_struct


def clockret_family(s, zr, nur, zf, nuf, blk, valid, cfg):
    from . import sequential_null
    nur = np.where(np.isfinite(nur), nur, 5.0)
    nuf = np.where(np.isfinite(nuf), nuf, 5.0)
    tod = np.asarray(s["tod"], np.int64)
    sgn = {T: trailing_sign(s["r"], T) for T in TS}
    _, zr_res = _rival(zr, nur, blk, s)
    _, zf_res = _rival(zf, nuf, blk, s)
    Ar, Af = family_periodic_state.screen_arrays(zr_res, nur), family_periodic_state.screen_arrays(zf_res, nuf)
    ok_slot = np.asarray(valid, bool) & (blk >= 0) & (np.arange(tod.size) >= max(TS))
    l_struct = 1.0 + math.log2(n_programs())
    val, prog = best(Ar, Af, sgn, tod, ok_slot, l_struct)
    a_f = cfg["alpha"] / len(cfg["families"])
    rng = np.random.default_rng(cfg.get("seed_x", 89_700_000) + 11)

    def _draw(j):
        return {"C": best(Ar, Af, sgn, tod, ok_slot, l_struct, int(rng.integers(7, 61)))[0]}
    ex = exact(prog, s, zr, nur, zf, nuf, blk, sgn, tod, l_struct) if prog is not None else None
    obs = val if (ex is not None and ex > 0) else -1e9   # EXACT FIRST: exact <= 0 cannot accept -> no null
    vals, taus, ks, drawn, nplan = sequential_null.run({"C": obs}, _draw, a_f, need_positive=True)
    tau = taus["C"]
    acc = bool(prog is not None and val > tau and val > 0 and ex is not None and ex > 0)
    rec = {"alpha_family": a_f, "tau": tau, "n_null": int(vals["C"].size), "n_planned": nplan, "k": ks["C"],
           "p": sequential_null.p_value(ks["C"], nplan) if ks["C"] <= sequential_null.k_allowed(a_f, nplan) else None,
           "l_struct": l_struct, "best": prog, "G_screen": val, "G_exact": ex, "accepted": acc}
    return rec


def heldout_bits(s, grids, prog, test):
    """Held-out bits of one accepted CLOCK-RET program (program alone + its rival, prequential on the full world)."""
    blk = np.where(s["presample"], -1, s["block"] - s["block"][~s["presample"]].min()).astype(np.int64)
    tod = np.asarray(s["tod"], np.int64)
    sgn = {T: trailing_sign(s["r"], T) for T in TS}
    fac = "f" if prog["kernel"] == "FLOW" else "r"
    z = np.asarray(grids[fac]["z"], float)
    nu = np.where(np.isfinite(grids[fac]["nu"]), grids[fac]["nu"], 5.0)
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = rival_cols(s, idx)
    bars, vals = program_cols(prog, sgn, tod, z.size)
    base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc))
    full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals)], loc_signs=[0] * (len(rc) + 1))
    g = full.bar_gains(z.size) - base.bar_gains(z.size)
    return float(g[np.asarray(test)].sum())

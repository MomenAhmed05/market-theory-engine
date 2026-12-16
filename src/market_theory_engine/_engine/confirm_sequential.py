"""Test ONE fixed program of the world pipeline on a WINDOW of a stream (a later period of the same
stream, or a new stream with the same mechanism).

The program is a single pre-specified actor, so its structure cost is 1 bit. It is fitted prequentially on the
whole stream (coefficients of a block use earlier blocks only), and its per-entry gains are summed on the window
bars only: G_w = sum of window gains - 1. Null, by family, recomputed the same way (gains on the window):
  CLOCK      rotations of the B* residual (actors_daily.DailyContext.rotate), actor rebuilt on them;
  PERIODIC   the same within-day rotation applied to the return and flow residuals (rotate_pair);
  STATE-X    the state series shifted by whole days (7 .. 60) relative to the residuals; gains are taken on the
             residuals after the HAR flow rival, so G_w is information beyond the rival.
p = (1 + #{null G_w >= G_w}) / (1 + n). FLOW-STATE programs are not handled here (no FLOW-STATE program was
accepted on development worlds; added when needed).

SEQUENTIAL null: the draws stop early (Besag-Clifford, as sequential_null): set SEQ_ALPHA = a and call with
n_null = N_MAX = ceil(4 / a); the draws stop as soon as the exceedances k > K = floor(a (N_MAX + 1) - 1). A
candidate with G_w <= 0 draws no null (it cannot pass). The p rule is unchanged: p = (1 + k) / (1 + drawn) <= a
<=> k <= K after all N_MAX draws (an early stop always gives p > a). SEQ_ALPHA = None -> the fixed n_null."""
import math

import numpy as np

from . import actors_daily

from . import actor_columns
from . import fitting
from . import family_periodic_state
from . import pipeline


def _clock_ctx(s, base_r, clock_name):
    clocks = actors_daily.daily_clocks(s)
    if "@" in clock_name:
        clocks = clocks + pipeline.cond_clocks(s, actors_daily.daily_clocks(s), (clock_name.split("@")[0],))
    return actors_daily.DailyContext(s, base_r, clocks)


def _window_gain(fr, win):
    return float(fr.gains[win[fr.bars]].sum())


SEQ_ALPHA = None


def _draws(fn, g, n_null):
    """null values fn(0), fn(1), ... with the sequential early stop (see the module note)."""
    if SEQ_ALPHA is None:
        return [fn(k) for k in range(n_null)]
    if not g > 0:
        return []
    K = int(math.floor(SEQ_ALPHA * (n_null + 1) - 1 + 1e-12))
    out, ex = [], 0
    for k in range(n_null):
        v = fn(k)
        out.append(v)
        ex += int(v >= g)
        if ex > K:
            break
    return out


def clock_test(s, grids, actor, win, n_null, seed):
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    ctx = _clock_ctx(s, base_r, actor[0])

    def gain(z, r):
        view = type("V", (), {})()
        view.__dict__.update(ctx.__dict__)
        view.z, view.r = z, r
        cols = actor_columns.daily_candidates(view, [tuple(actor)])[0]["cols"]["r"]
        fr = fitting.fit(z, ctx.nu, ctx.blk, loc_cols=[(c[1], c[2]) for c in cols if c[0] == "loc"],
                   scale_cols=[(c[1], c[2]) for c in cols if c[0] == "scale"],
                   loc_signs=[c[3] for c in cols if c[0] == "loc"] or None)
        return _window_gain(fr, win) - 1.0
    g = gain(ctx.z, ctx.r)
    nulls = _draws(lambda k: gain(*ctx.rotate(seed + k)), g, n_null)
    return g, nulls


def periodic_test(s, grids, prog, win, n_null, seed):
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    ctx = actors_daily.DailyContext(s, base_r, actors_daily.daily_clocks(s))
    zr, nur = ctx.z, ctx.nu
    zf = np.asarray(grids["f"]["z"], float)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0)
    ok = ctx.scored & np.isfinite(zr)
    n = zr.size
    ticks = np.flatnonzero((np.arange(n) % int(prog["period_bars"]) == int(prog["phase_bar"])) & ok)
    bars = family_periodic_state._episode_bars(ticks, ctx.valid & ok, int(prog["w_post"]), n)
    one = np.ones(bars.size)
    ker = prog["kernel"]
    sign = 1 if ker.endswith("+") else (-1 if ker.endswith("-") else 0)

    def gain(a, b):
        if ker == "VOL":
            return _window_gain(fitting.fit(a, nur, ctx.blk, scale_cols=[(bars, one)]), win) - 1.0
        if ker.startswith("PRICE"):
            return _window_gain(fitting.fit(a, nur, ctx.blk, loc_cols=[(bars, one)], loc_signs=[sign]), win) - 1.0
        return (_window_gain(fitting.fit(b, nuf, ctx.blk, loc_cols=[(bars, one)], loc_signs=[sign]), win)
                + _window_gain(fitting.fit(a, nur, ctx.blk, loc_cols=[(bars, one)], loc_signs=[0]), win) - 1.0)
    g = gain(zr, zf)
    rot = (ctx.bpd, ctx.rot[0], ctx.rot[1], ctx.min_day)
    nulls = _draws(lambda k: gain(*family_periodic_state.rotate_pair(seed + k, zr, zf, ctx.scored, *rot)), g, n_null)
    return g, nulls


def statex_test(s, grids, prog, win, n_null, seed):
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    ctx = actors_daily.DailyContext(s, base_r, actors_daily.daily_clocks(s))
    zr, nur = ctx.z, ctx.nu
    zf = np.asarray(grids["f"]["z"], float)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0)
    blk, nblk, valid, n = ctx.blk, ctx.nblk, ctx.valid, zr.size
    cz = np.r_[0.0, np.cumsum(np.where(np.isfinite(zf), zf, 0.0))]
    har = []
    for w in family_periodic_state.HAR:
        v = np.full(n, np.nan)
        v[w:] = cz[w:n] - cz[:n - w]
        idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
        har.append((idx, v[idx]))
    zr_res = fitting.adjusted_z(zr, fitting.fit(zr, nur, blk, loc_cols=har, loc_signs=[0] * len(har)))
    zf_res = fitting.adjusted_z(zf, fitting.fit(zf, nuf, blk, loc_cols=har, loc_signs=[0] * len(har)))
    var = family_periodic_state.state_value(s, zr, zf, prog["state"])          # incl. DD_* / INVD_* states
    ker, wp = prog["kernel"], int(prog["w_post"])
    sign = 1 if ker.endswith("+") else -1

    def gain(v):
        ticks = family_periodic_state._crossings(v, blk, nblk, float(prog["level"]), prog["side"] == "upper", valid)
        keep, last = [], -1
        for t in ticks:
            if t > last:
                keep.append(t)
                last = t + wp
        bars = family_periodic_state._episode_bars(np.asarray(keep, np.int64), valid, wp, n)
        if bars.size == 0:
            return -1.0
        one = np.ones(bars.size)
        if ker == "VOL":
            return _window_gain(fitting.fit(zr_res, nur, blk, scale_cols=[(bars, one)]), win) - 1.0
        if ker.startswith("PRICE"):
            return _window_gain(fitting.fit(zr_res, nur, blk, loc_cols=[(bars, one)], loc_signs=[sign]), win) - 1.0
        return (_window_gain(fitting.fit(zf_res, nuf, blk, loc_cols=[(bars, one)], loc_signs=[sign]), win)
                + _window_gain(fitting.fit(zr_res, nur, blk, loc_cols=[(bars, one)], loc_signs=[0]), win) - 1.0)
    g = gain(var)
    rng = np.random.default_rng(seed)
    nulls = _draws(lambda k: gain(np.roll(var, int(rng.integers(7, 61)) * 288)), g, n_null)
    return g, nulls


def dated_test(s, grids, prog, win, n_null, seed):
    """One fixed dated program: prequential gain (its episode column alone on the return
    residual) summed on the window, minus 1 structure bit. Null: the day-set flag rolled by whole
    local days (7..60), clock bin fixed, same program refitted (sequential early stop)."""
    from . import family_dated
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    ctx = actors_daily.DailyContext(s, base_r, actors_daily.daily_clocks(s))
    zd = family_dated._zone_data(s, prog.get("zone", "UTC"))

    def gain(shift):
        bars, _ = family_dated._episode_bars_from(zd, prog, shift)
        if bars.size == 0:
            return -1.0
        fr = fitting.fit(ctx.z, ctx.nu, ctx.blk, loc_cols=[(bars, np.ones(bars.size))], loc_signs=[0])
        return _window_gain(fr, win) - 1.0
    g = gain(0)
    rng = np.random.default_rng(seed)
    nulls = _draws(lambda k: gain(int(rng.integers(7, 61))), g, n_null)
    return g, nulls


def window_test(s, grids, accepted, win, n_null=200, seed=0):
    fam = accepted["family"]
    if fam == "CLOCK-FLOC":                             # the clock actor on the FLOW factor
        g, nulls = clock_test(dict(s, r=np.asarray(s["f"], float)), {"r": grids["f"]}, accepted["actor"], win,
                              n_null, seed)
    elif fam.startswith("CLOCK"):
        g, nulls = clock_test(s, grids, accepted["actor"], win, n_null, seed)
    elif fam == "PERIODIC":
        g, nulls = periodic_test(s, grids, accepted, win, n_null, seed)
    elif fam == "STATE-X":
        g, nulls = statex_test(s, grids, accepted["program"], win, n_null, seed)
    elif fam == "DATED":
        g, nulls = dated_test(s, grids, accepted["program"], win, n_null, seed)
    elif fam == "OOV":
        from . import family_oov
        g, nulls = family_oov.confirm_test(s, grids, accepted["program"], win, n_null, seed)
    else:
        return {"family": fam, "G_window": None, "p": None, "note": "family not handled"}
    nm = np.asarray(nulls)
    if nm.size == 0:                                     # scoring only (held-out bits), no test
        return {"family": fam, "G_window": float(g), "p": None, "n_null": 0}
    return {"family": fam, "G_window": float(g), "p": float((1 + np.sum(nm >= g)) / (1 + nm.size)),
            "null_q95": float(np.quantile(nm, 0.95)), "n_null": int(nm.size)}

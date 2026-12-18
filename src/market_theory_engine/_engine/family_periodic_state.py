"""Extra calibrated families for the world pipeline: PERIODIC and STATE-X.

PERIODIC (residual-driven proposals). After the clock families, the proposer looks at what is LEFT (the B*
residual z after the accepted clock actors) for a cycle whose period is NOT a divisor of one day (those are already
the daily clocks): P in PERIODS (bars; 1 h .. 48 h on the 5-min grid, every 5 minutes up to 6 h, then every 15 min).
For every (P, phase) the proposal statistic is the standardised phase-bin sum of z (location; w_post bars after the
phase) and of log(z^2) (VOL). The best PROPOSALS (top K_PROP by |statistic|) are scored EXACTLY (fitting.fit:
PRICE+/- or VOL column on the episode bars, prequential) and the family statistic is the best exact G = gain -
L_struct, L_struct = 1 + log2(number of (P, phase, kernel, w_post) programs). The null repeats the WHOLE proposal +
exact scoring on rotated residuals (N_NULL); accept iff G > tau (= (1 - alpha_f) quantile) and G > 0; sequential
(<= MAX_STEPS) with refit. (All periods share one 288-bar rotation; there is no per-day offset, and no step-down
over equally long periods.)

STATE-X (compositional state programs). Programs are built from parts:
      state variable (past-only, at bar t from bars < t) x comparison (crossing of a past-only quantile threshold,
      one side, levels LEVELS) x kernel (PRICE+/-, FLOW+/- = flow column in f + free-sign impact in r, VOL) x
      response window (w_post bars).
    State variables: TRET_W trailing log return over W in (288, 864, 1440) bars (multi-day drawdown / run-up);
    EMAF_H exponential moving average of flow, half-life H in (12, 48, 144) bars (inventory proxy: a market maker
    holds minus the accumulated flow); RLVL_S distance of the close to the nearest round level at step S =
    (0.5%, 1%, 2.5%) of the stream's median price, signed, as a share of the step (stop ladders cluster at round
    numbers); VREG realised volatility over 48 bars / its median over the past 30 days (volatility regime); SHOCK
    bars since the last |z| > 4 (aftershocks).
    Episodes: tick at a crossing, then w_post bars; one episode at a time. Gain: fitting.fit prequential on the
    episode columns, scored AGAINST the generic flow rival = B* + HAR flow lags (sums of standardised flow over 12,
    48, 288, 864 bars, the HAR part of R+, rival_plus.HAR): I = gain(rival + actor) - gain(rival) - L_struct.
    Family statistic = max I. Null: P-trig = the state-variable series shifted by whole days (7 .. 60) relative to z
    (N_NULL), the whole family re-scored; accept iff I > tau and I > 0."""
import math

import numpy as np
import pandas as pd

from . import fitting


def state_value(s, zr, zf, name):
    """One state series by name (standard states, or the extra states DD_* / INVD_*)."""
    if name.startswith(("DD_", "INVD_")):
        return extra_states(s)[name]
    if name == "ABSF1":                                # |flow SHOCK of the previous bar| (statex_absflow)
        return np.abs(np.r_[np.nan, np.asarray(zf, float)[:-1]])
    if name.startswith(("TRET_S_", "BRK")):                # short-horizon states
        return short_states(s)[name]
    if name in ("ZF1", "ZR1"):                          # signed SHOCK states (previous bar)
        return np.r_[np.nan, np.asarray(zf if name == "ZF1" else zr, float)[:-1]]
    return state_variables(s, zr, zf)[name]

PERIODS = sorted(set(list(range(12, 73)) + list(range(75, 577, 3))) - {d for d in range(12, 577) if 288 % d == 0})
W_POST_X = (1, 3, 6)
K_PROP = 40
LEVELS = (0.01, 0.001)
HAR = (12, 48, 288, 864)


# ---------------------------------------------------------------- shared helpers
def screen_arrays(z, nu):
    """Per-bar score and information of the Student-t log density at 0 effect (location and log-scale)."""
    zz = np.where(np.isfinite(z), z, 0.0)
    nn = np.where(np.isfinite(nu), nu, 5.0)
    return {"psi": (nn + 1.0) * zz / (nn + zz * zz), "inf": (nn + 1.0) / (nn + 3.0),
            "psv": (nn + 1.0) * zz * zz / (nn + zz * zz) - 1.0, "inv": 2.0 * nn / (nn + 3.0),
            "ok": np.isfinite(z)}


def screen_gain(A, bars, kind, sign=0):
    """SCREEN statistic in bits for one column on `bars`: score^2 / (2 information) (likelihood-ratio approximation of
    the code gain) minus 0.5 log2(1 + information) (parameter cost); a signed kernel scores 0 if the score has the
    wrong sign. The SAME statistic is used on real data and on every null replicate, so the family test is calibrated;
    an accepted program is re-scored EXACTLY (fitting.fit) before it counts."""
    b = bars[A["ok"][bars]]
    if b.size == 0:
        return 0.0
    if kind == "VOL":
        s, i = A["psv"][b].sum(), A["inv"][b].sum()
    else:
        s, i = A["psi"][b].sum(), A["inf"][b].sum()
        if sign and np.sign(s) != sign:
            return 0.0
    return float(s * s / (2.0 * i) / math.log(2.0) - 0.5 * math.log2(1.0 + i))


def _episode_bars(ticks, valid, w, n):
    out = []
    for t in ticks:
        k, u = 0, t
        while k < w and u < n:
            if valid[u]:
                out.append(u)
                k += 1
            u += 1
    return np.unique(np.asarray(out, np.int64))


def _gain_loc(z, nu, blk, bars, x, sign, extra=()):
    cols = list(extra) + [(bars, x)]
    sg = [0] * len(extra) + [sign]
    return fitting.fit(z, nu, blk, loc_cols=cols, loc_signs=sg).total


def _gain_vol(z, nu, blk, bars, extra=()):
    return fitting.fit(z, nu, blk, loc_cols=list(extra), loc_signs=[0] * len(extra) or None,
                 scale_cols=[(bars, np.ones(bars.size))]).total


# ---------------------------------------------------------------- PERIODIC
def periodic_programs():
    return [(P, ph, k, w) for P in PERIODS for ph in range(P) for k in ("PRICE", "VOL", "FLOW") for w in W_POST_X]


def periodic_stat(zr, zf, ok):
    """Proposals: for each period P and phase, the standardised phase-bin sum of the return residual zr (PRICE), of
    log(zr^2) + 1.27 (VOL; centred for a t5-like residual) and of the FLOW residual zf (FLOW: the flow factor is where
    a scheduled flow lives once B* has regressed returns on flow). Top K_PROP (stat, P, phase, kind, sign)."""
    n = zr.size
    a = {"PRICE": np.where(ok, zr, 0.0), "VOL": np.where(ok, np.log(np.maximum(zr * zr, 1e-12)) + 1.27, 0.0),
         "FLOW": np.where(ok & np.isfinite(zf), zf, 0.0)}
    var = {"PRICE": 1.0, "VOL": 4.9, "FLOW": 1.0}
    cnt = ok.astype(float)
    t = np.arange(n)
    props = []
    for P in PERIODS:
        ph = t % P
        c = np.maximum(np.bincount(ph, cnt, P), 1)
        for kind, x in a.items():
            st = np.bincount(ph, x, P) / np.sqrt(c * var[kind])
            j = int(np.argmax(np.abs(st)))
            props.append((abs(float(st[j])), P, j, kind, float(np.sign(st[j]))))
    props.sort(reverse=True)
    return props[:K_PROP]


def periodic_best(zr, nur, zf, nuf, valid, ok, l_struct):
    best = (-np.inf, None)
    n = zr.size
    Ar, Af = screen_arrays(zr, nur), screen_arrays(zf, nuf)
    for _, P, ph, kind, sgn in periodic_stat(zr, zf, ok):
        ticks = np.flatnonzero((np.arange(n) % P == ph) & ok)
        for w in W_POST_X:
            bars = _episode_bars(ticks, valid & ok, w, n)
            if bars.size < 30:
                continue
            if kind == "FLOW":
                g = screen_gain(Af, bars, "LOC", int(sgn)) + screen_gain(Ar, bars, "LOC", 0)
                ker = "FLOW+" if sgn > 0 else "FLOW-"
            elif kind == "VOL":
                g, ker = screen_gain(Ar, bars, "VOL"), "VOL"
            else:
                g = screen_gain(Ar, bars, "LOC", int(sgn))
                ker = "PRICE+" if sgn > 0 else "PRICE-"
            G = g - _cost(l_struct, (kind, w))
            if G > best[0]:
                best = (G, {"period_bars": P, "period_hours": P / 12, "phase_bar": ph, "kernel": ker, "w_post": w,
                            "bars": bars, "sign": int(sgn)})
    return best


def rotate_pair(seed, zr, zf, scored, bpd, lo, hi, min_day):
    """P-rotation (as actors_daily.DailyContext.rotate) applied with the SAME day shifts to both residuals."""
    rng = np.random.default_rng(seed)
    a, b = zr.copy(), zf.copy()
    for d in range(zr.size // bpd):
        idx = np.flatnonzero(scored[d * bpd:(d + 1) * bpd]) + d * bpd
        if idx.size < max(min_day, lo + hi + 1):
            continue
        k = int(rng.integers(lo, idx.size - hi + 1))
        a[idx] = np.roll(zr[idx], k)
        b[idx] = np.roll(zf[idx], k)
    return a, b


def _cost(l_struct, key):
    """Structure cost: the flat family cost, or the two-part class-prior cost of the program's class."""
    return l_struct(key) if callable(l_struct) else l_struct


def _exact_periodic(prog, zr, nur, zf, nuf, blk, l_struct):
    bars, ker = prog["bars"], prog["kernel"]
    one = np.ones(bars.size)
    c = _cost(l_struct, (ker.rstrip("+-"), prog["w_post"]))
    if ker == "VOL":
        return _gain_vol(zr, nur, blk, bars) - c
    if ker.startswith("PRICE"):
        return _gain_loc(zr, nur, blk, bars, one, prog["sign"]) - c
    return (_gain_loc(zf, nuf, blk, bars, one, prog["sign"]) + _gain_loc(zr, nur, blk, bars, one, 0)) - c


def _remove(prog, zr, nur, zf, nuf, blk):
    bars, ker = prog["bars"], prog["kernel"]
    one = np.ones(bars.size)
    if ker == "VOL":
        return fitting.adjusted_z(zr, fitting.fit(zr, nur, blk, scale_cols=[(bars, one)])), zf
    zr2 = fitting.adjusted_z(zr, fitting.fit(zr, nur, blk, loc_cols=[(bars, one)], loc_signs=[prog["sign"] if ker.startswith("PRICE") else 0]))
    if ker.startswith("FLOW"):
        zf = fitting.adjusted_z(zf, fitting.fit(zf, nuf, blk, loc_cols=[(bars, one)], loc_signs=[prog["sign"]]))
    return zr2, zf


def periodic_family(zr, nur, zf, nuf, blk, valid, scored, rot, cfg):
    """rot = (bpd, lo, hi, min_day) of the P-rot' null (DailyContext settings). Returns the family record and the
    residuals (zr, zf) after the accepted periodic actors (STATE-X runs on what is left)."""
    ok = scored & np.isfinite(zr)
    l_struct = 1.0 + math.log2(len(periodic_programs()))
    flat = l_struct
    if cfg.get("prior_corpus") is not None:                # class prior from the library corpus
        from . import priors
        pri = priors.ClassPrior([tuple(c) for c in cfg["prior_corpus"]], {"PERIODIC": 9})
        l_struct = lambda key: pri.relative_bits(("PERIODIC", key[0], int(key[1])), flat)     # noqa: E731
    if cfg.get("auto_cost_fn") is not None:              # honest charge
        l_struct = lambda key: cfg["auto_cost_fn"]("PERIODIC", key)     # noqa: E731
    a_f = cfg["alpha"] / len(cfg["families"])
    if cfg.get("reach_fix"):                            # reachable sequential null
        from . import sequential_null
        g1 = periodic_best(zr, nur, zf, nuf, valid, ok, l_struct)[0]

        def _draw(j):
            a, b = rotate_pair(cfg["seed_x"] + j, zr, zf, scored, *rot)
            return {"P": periodic_best(a, nur, b, nuf, valid, ok, l_struct)[0]}
        vals, taus, _, _, _ = sequential_null.run({"P": g1 if np.isfinite(g1) else -1e9}, _draw, a_f,
                                   need_positive=not cfg.get("auto_v2"))
        nm, tau = vals["P"], taus["P"]
    else:
        nulls = []
        for j in range(cfg["n_null_x"]):
            a, b = rotate_pair(cfg["seed_x"] + j, zr, zf, scored, *rot)
            nulls.append(periodic_best(a, nur, b, nuf, valid, ok, l_struct)[0])
        nm = np.array(nulls)
        tau = float(np.quantile(nm, 1.0 - a_f))
    steps, zc, fc = [], zr.copy(), zf.copy()
    for _ in range(cfg["max_steps"]):
        G, prog = periodic_best(zc, nur, fc, nuf, valid, ok, l_struct)
        if prog is None:
            break
        exact = _exact_periodic(prog, zc, nur, fc, nuf, blk, l_struct)
        if cfg.get("auto_v2"):                           # exact gain (no charge) > log2(#families)
            exact = exact + float(_cost(l_struct, (prog["kernel"].rstrip("+-"), prog["w_post"])))
            accepted = bool(G > tau and exact > math.log2(len(cfg["families"])))
        else:
            accepted = bool(G > tau and G > 0 and exact > 0)
        rec = {k: v for k, v in prog.items() if k != "bars"}
        rec.update({"G_screen": float(G), "G_exact": float(exact), "accepted": accepted,
                    "p_first_step_null": float((1 + np.sum(nm >= G)) / (1 + nm.size))})
        steps.append(rec)
        if not accepted:
            break
        zc, fc = _remove(prog, zc, nur, fc, nuf, blk)
    return ({"alpha_family": a_f, "tau": tau, "n_null": int(nm.size), "null_max": [round(float(x), 4) for x in nm],
             "l_struct": "class prior" if callable(l_struct) else flat, "steps": steps,
             "accepted": [x for x in steps if x["accepted"]]}, zc, fc)


# ---------------------------------------------------------------- STATE-X
def state_variables(s, zr, zf):
    """Past-only state series (value at bar t uses bars < t)."""
    n = s["r"].size
    r0 = np.where(np.isfinite(s["r"]), s["r"], 0.0)
    f0 = np.where(np.isfinite(s["f"]), s["f"], 0.0)
    cr = np.r_[0.0, np.cumsum(r0)]
    out = {}
    for W in (288, 864, 1440):
        v = np.full(n, np.nan)
        v[W:] = cr[W:n] - cr[:n - W]
        out[f"TRET_{W}"] = v
    for H in (12, 48, 144):
        a = 1.0 - 0.5 ** (1.0 / H)
        e = np.zeros(n)
        acc = 0.0
        for t in range(n):
            e[t] = acc
            acc = (1 - a) * acc + a * f0[t]
        out[f"EMAF_{H}"] = e
    close = s["close"]
    lastc = np.r_[np.nan, close[:-1]]
    med = float(np.nanmedian(close))
    for frac in (0.005, 0.01, 0.025):
        step = med * frac
        v = (lastc / step) - np.round(lastc / step)
        out[f"RLVL_{frac}"] = v
    rv = np.r_[np.nan, np.sqrt(np.convolve(r0 ** 2, np.ones(48), "full")[:n - 1] / 48)]
    medrv = np.array([np.nanmedian(rv[max(0, t - 8640):t]) if t > 288 else np.nan for t in range(0, n, 288)])
    medrv = np.repeat(medrv, 288)[:n]
    out["VREG"] = rv / medrv
    big = np.abs(np.where(np.isfinite(zr), zr, 0.0)) > 4.0
    since = np.zeros(n)
    last = -10 ** 9
    for t in range(n):
        since[t] = t - last
        if big[t]:
            last = t
    out["SHOCK"] = np.minimum(since, 5000.0)
    return out


def short_states(s):
    """ Past-only SHORT-HORIZON states (value at t uses bars < t), generic microstructure triggers:
    TRET_S_W  trailing log return over W in (12, 36, 72) bars (short drawdown / run-up: forced selling, momentum);
    BRKH_288  log of the last close minus the max close of the 288 bars before it (<= 0; ~0 = at a new 1-day high);
    BRKL_288  log of the last close minus the min close of the 288 bars before it (>= 0; ~0 = at a new 1-day low)
              (range breakouts: stop orders cluster beyond the recent high / low)."""
    n = s["r"].size
    r0 = np.where(np.isfinite(s["r"]), s["r"], 0.0)
    cr = np.r_[0.0, np.cumsum(r0)]
    out = {}
    for W in (12, 36, 72):
        v = np.full(n, np.nan)
        v[W:] = cr[W:n] - cr[:n - W]
        out[f"TRET_S_{W}"] = v
    close = np.asarray(s["close"], float)
    lc = pd.Series(np.log(np.where(close > 0, close, np.nan))).ffill()
    prev_max = lc.shift(2).rolling(288, min_periods=144).max().to_numpy()     # bars t-289 .. t-2
    prev_min = lc.shift(2).rolling(288, min_periods=144).min().to_numpy()
    last = lc.shift(1).to_numpy()                                                # bar t-1
    out["BRKH_288"] = 1e4 * (last - prev_max)
    out["BRKL_288"] = 1e4 * (last - prev_min)
    return out


def extra_states(s):
    """ Past-only extra states: DD_W = log drawdown (bp) of the last close from its max over the past W
    bars (W 864, 2016); INVD_rho = cumulative flow with decay rho (0.99, 0.995, 0.999), the inventory form."""
    n = s["r"].size
    close = np.asarray(s["close"], float)
    lc = np.log(np.where(np.isfinite(close), close, np.nan))
    lc = pd.Series(lc).ffill().to_numpy()
    out = {}
    for W in (864, 2016):
        mx = pd.Series(lc).rolling(W, min_periods=W // 2).max().to_numpy()
        v = np.full(n, np.nan)
        v[1:] = 1e4 * (lc[:-1] - mx[:-1])
        out[f"DD_{W}"] = v
    f0 = np.where(np.isfinite(s["f"]), s["f"], 0.0)
    for rho in (0.99, 0.995, 0.999):
        e = np.zeros(n)
        acc = 0.0
        for t in range(n):
            e[t] = acc
            acc = rho * acc + f0[t]
        out[f"INVD_{rho}"] = e
    return out


def vol_har(z, blk):
    """ Past-only VOLATILITY rival columns (log-scale): for w in HAR, v_w(t) = log(mean z^2 over the finite
    z of bars t-w .. t-1), z = the factor's residual. About 0 where the baseline scale fits; it absorbs generic volatility
    clustering that the baseline misses (a regime switch, aftershocks), so a STATE-X program is credited only with the
    information BEYOND it (the volatility analogue of the HAR flow rival)."""
    n = z.size
    fin = np.isfinite(z)
    c2 = np.r_[0.0, np.cumsum(np.where(fin, z * z, 0.0))]
    cn = np.r_[0.0, np.cumsum(fin.astype(float))]
    cols = []
    for w in HAR:
        v = np.full(n, np.nan)
        cnt = cn[w:n] - cn[:n - w]
        m2 = (c2[w:n] - c2[:n - w]) / np.maximum(cnt, 1.0)
        v[w:] = np.where(cnt >= max(3, w // 4), np.log(np.maximum(m2, 1e-6)), np.nan)
        idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
        cols.append((idx, v[idx]))
    return cols


def _crossings(v, blk, nblk, level, upper, valid):
    """Ticks where v crosses its past-only (blocks < b) quantile threshold into the tail; one episode at a time
    is enforced by the caller."""
    q = 1.0 - level if upper else level
    thr = np.full(nblk + 1, np.nan)
    fin = np.isfinite(v)
    for b in range(nblk):                         # vectorised: the same past set, the same quantile
        x = v[(blk < b) & fin]
        if x.size >= 2000:
            thr[b] = np.quantile(x, q)
    th = thr[np.clip(blk, 0, nblk)]
    beyond = (v > th) if upper else (v < th)
    beyond &= np.isfinite(th) & np.isfinite(v) & (blk >= 0) & valid
    prev = np.r_[False, beyond[:-1]]
    return np.flatnonzero(beyond & ~prev)


GRID = {"levels": LEVELS, "wposts": (6, 24, 72)}
# The own-series convention applied to the second moment: cfg 'own_vol_background' drops VOL kernels on
# r-derived states. A VOL-kernel actor whose trigger is the return series' own history (ZR1 shocks, VREG, TRET,
# RLVL, DD, SHOCK) measures how the baseline's volatility model misses the series' own volatility dynamics
# (clipped GARCH under-reacts, raw GARCH over-reacts to isolated jumps, the score-driven model under-reacts to
# GARCH-t moves), which is background, not an actor. VOL after FLOW-derived states (EMAF, ZF1, INVD) stays a
# cross-series actor.
R_OWN_STATES = ("TRET", "RLVL", "VREG", "SHOCK", "ZR1", "DD_", "BRK")        # overridden by cfg statex_levels / statex_wposts
# volume / OI states: the volume-volatility link is generic background too (no VOL kernel)
VOL_BG_STATES = ("ZO1", "ZV1")


def flow_oi_states(s, blk, nblk):
    """ Past-only states:
    ZO1 = previous-bar OI change BEYOND the generic accounting link: residual of o_t (bp OI change) regressed on
          [1, f_t, |f_t|, f_t-1, |f_t-1|, lv_t, lv_t-1] (lv = log volume), coefficients fitted on blocks < b (least
          squares on o winsorised at its past 1 / 99 %), divided by the past MAD of the residual; value at t uses bar t-1;
    ZV1 = previous-bar volume shock: lv minus its past (blocks < b) median in the same 5-minute slot, / past MAD.
    ZO1 is absent when OI does not vary."""
    n = s["r"].size
    f = np.asarray(s["f"], float)
    vol = np.asarray(s["volume"], float)
    lv = np.log(np.where(vol > 0, vol, np.nan))
    tod = np.asarray(s["tod"], np.int64)
    out = {}
    zv = np.full(n, np.nan)
    for b in range(1, nblk + 1):
        cur = np.flatnonzero(blk == b)
        if cur.size == 0:
            continue
        past = (blk >= 0) & (blk < b) & np.isfinite(lv)
        if past.sum() < 2000:
            continue
        med = np.full(288, np.nan)
        pt, pv = tod[past], lv[past]
        for k in range(288):
            x = pv[pt == k]
            if x.size:
                med[k] = np.median(x)
        dev = pv - med[pt]
        mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev))) + 1e-12
        zv[cur] = (lv[cur] - med[tod[cur]]) / mad
    out["ZV1"] = np.r_[np.nan, zv[:-1]]
    if s.get("oi_varies"):
        o = np.asarray(s["o"], float)
        f0, lv0 = np.nan_to_num(f), np.nan_to_num(lv)
        f1, lv1 = np.r_[0.0, f0[:-1]], np.r_[0.0, lv0[:-1]]
        X = np.column_stack([np.ones(n), f0, np.abs(f0), f1, np.abs(f1), lv0, lv1])
        zo = np.full(n, np.nan)
        ok = np.isfinite(o) & np.isfinite(lv) & (blk >= 0)
        for b in range(1, nblk + 1):
            cur = np.flatnonzero(blk == b)
            past = ok & (blk < b)
            if cur.size == 0 or past.sum() < 2000:
                continue
            lo, hi = np.quantile(o[past], [0.01, 0.99])
            coef = np.linalg.lstsq(X[past], np.clip(o[past], lo, hi), rcond=None)[0]
            e_past = o[past] - X[past] @ coef
            mad = 1.4826 * np.median(np.abs(e_past - np.median(e_past))) + 1e-12
            zo[cur] = (o[cur] - X[cur] @ coef) / mad
        out["ZO1"] = np.r_[np.nan, zo[:-1]]
    return out


def _sx_kernels(name):
    if name == "ABSF1":
        return ("PRICE+", "PRICE-", "FLOW+", "FLOW-", "VOL", "SIGNF+", "SIGNF-")
    return ("PRICE+", "PRICE-", "FLOW+", "FLOW-", "VOL")


def _sx_sides(name):
    return ("upper",) if name == "ABSF1" else ("upper", "lower")


def statex_programs(svars):
    return [(name, lv, side, ker, w) for name in svars for lv in GRID["levels"] for side in _sx_sides(name)
            for ker in _sx_kernels(name) for w in GRID["wposts"]]


def _signed_episode_bars(ticks, signs, valid, w, n):
    """ post bars of signed episodes: overlaps accumulate direction, zeros dropped."""
    acc = {}
    for t, sg in zip(ticks, signs):
        if not np.isfinite(sg) or sg == 0:
            continue
        k, u = 0, int(t)
        while k < w and u < n:
            if valid[u]:
                acc[u] = acc.get(u, 0.0) + float(sg)
                k += 1
            u += 1
    bars = np.array(sorted(u for u, v in acc.items() if v != 0), dtype=int)
    dirs = np.sign(np.array([acc[u] for u in bars], float)) if bars.size else np.array([])
    return bars, dirs


def statex_best(svars, s, R, blk, nblk, valid, l_struct, top=None, k_top=20):
    """Best program by I against the HAR flow rival, SCREENED on the rival's prequential residuals (zr_res, zf_res:
    the HAR columns fitted once and removed, fitting.adjusted_z); the accepted program is re-scored exactly by
    statex_exact. R = dict with zr_res, zf_res, nur, nuf. top: a list that receives the k_top best
    (screen value, program) pairs (for the 'exact selection above tau' rule)."""
    import heapq
    n = s["r"].size
    best = (-np.inf, None)
    cnt = 0
    Ar, Af = R["Ar"], R["Af"]
    for name, v in svars.items():
        for lv in GRID["levels"]:
            for side in _sx_sides(name):
                ticks = _crossings(v, blk, nblk, lv, side == "upper", valid)
                if name.startswith("CF_") and s.get("tod") is not None:   # funding bars only
                    ticks = ticks[np.isin(np.asarray(s["tod"])[ticks], (0, 96, 192))]
                if ticks.size < 10:
                    continue
                for w in GRID["wposts"]:
                    keep, last_end = [], -1
                    for t in ticks:                       # one episode at a time
                        if t > last_end:
                            keep.append(t)
                            last_end = t + w
                    bars = _episode_bars(np.asarray(keep), valid, w, n)
                    if bars.size < 30:
                        continue
                    for ker in _sx_kernels(name):
                        if ker == "VOL" and GRID.get("own_vol_background") and name.startswith(R_OWN_STATES):
                            continue          # own-series second moment = background (convention)
                        if ker == "VOL" and name.startswith(VOL_BG_STATES):
                            continue          # volume / OI -> volatility = generic background
                        pdirs, pbars = None, bars
                        if ker.startswith("SIGNF"):      # sign-following PRICE kernel
                            zf1 = svars.get("ZF1")
                            if zf1 is None:
                                continue
                            sgn_t = np.sign(np.asarray(zf1, float)[np.asarray(keep)])
                            if ker == "SIGNF-":
                                sgn_t = -sgn_t
                            pbars, pdirs = _signed_episode_bars(np.asarray(keep), sgn_t, valid, w, n)
                            ob = Ar["ok"][pbars] if pbars.size else np.array([], bool)
                            bb, dd = pbars[ob], pdirs[ob]
                            i_ = float(np.sum(Ar["inf"][bb])) if bb.size else 0.0
                            s_ = float(np.sum(dd * Ar["psi"][bb])) if bb.size else 0.0
                            g = (s_ * s_ / (2 * i_) / math.log(2) - 0.5 * math.log2(1 + i_)) if (s_ > 0 and i_ > 0) else 0.0
                        elif ker == "VOL":
                            g = screen_gain(Ar, bars, "VOL")
                        elif ker.startswith("PRICE"):
                            g = screen_gain(Ar, bars, "LOC", 1 if ker.endswith("+") else -1)
                        else:
                            sg = 1 if ker.endswith("+") else -1
                            g = screen_gain(Af, bars, "LOC", sg) + screen_gain(Ar, bars, "LOC", 0)
                        val = g - _cost(l_struct, (name.split("_")[0], side, ker, w))
                        progd = {"state": name, "level": lv, "side": side, "kernel": ker, "w_post": w,
                                 "episodes": len(keep), "bars": pbars}
                        if pdirs is not None:
                            progd["dirs"] = pdirs
                        if top is not None:
                            cnt += 1
                            item = (val, cnt, progd)
                            if len(top) < k_top:
                                heapq.heappush(top, item)
                            elif val > top[0][0]:
                                heapq.heapreplace(top, item)
                        if val > best[0]:
                            best = (val, progd)
    return best


def statex_exact(prog, R, blk, l_struct):
    """Exact I of one program against the HAR rival: gain(rival + actor) - gain(rival) - L_struct (joint fits)."""
    har, nh = R["har"], len(R["har"])
    vr, vf = R.get("vol_r", []), R.get("vol_f", [])           # volatility rival (empty = base rival)
    bars, ker = prog["bars"], prog["kernel"]
    one = np.ones(bars.size)
    if R.get("info_rival"):
        # Information-matched rival R(phi) for STATE-X: decile bins of the trigger state (past-only cut points),
        # one indicator column per bin - location on the response channel, log-scale for VOL. The actor must beat
        # the generic smooth use of its own trigger information, otherwise smooth state dependence (volatility or
        # flow as a smooth always-on function of the state) would be credited to an episodic STATE-X actor.
        from . import rival
        bid = rival.decile_bins(R["svars"][prog["state"]], blk, R["nblk"])
        ib = [(np.flatnonzero(bid == k), np.ones(int(np.sum(bid == k)))) for k in range(rival.NBIN)]
        ib = [c for c in ib if c[0].size > 0]
        if ker == "VOL":
            vr = list(vr) + ib
        else:
            har = list(har) + ib
            nh = len(har)
    _bc = R.setdefault("_sxbase", {})          # base fits are program-invariant; cache (pure speed)
    _bk = (prog["state"] if R.get("info_rival") else "", ker == "VOL")
    if ("r",) + _bk not in _bc:
        _bc[("r",) + _bk] = fitting.fit(R["zr"], R["nur"], blk, loc_cols=har, loc_signs=[0] * nh, scale_cols=vr).total
    base_r = _bc[("r",) + _bk]
    if ker == "VOL":
        g = fitting.fit(R["zr"], R["nur"], blk, loc_cols=har, loc_signs=[0] * nh, scale_cols=vr + [(bars, one)]).total - base_r
    elif ker.startswith("SIGNF"):      # signed actor column, effect constrained > 0
        g = fitting.fit(R["zr"], R["nur"], blk, loc_cols=har + [(bars, prog["dirs"])],
                  loc_signs=[0] * nh + [1], scale_cols=vr).total - base_r
    elif ker.startswith("PRICE"):
        g = fitting.fit(R["zr"], R["nur"], blk, loc_cols=har + [(bars, one)],
                  loc_signs=[0] * nh + [1 if ker.endswith("+") else -1], scale_cols=vr).total - base_r
    else:
        sg = 1 if ker.endswith("+") else -1
        if ("f",) + _bk not in _bc:
            _bc[("f",) + _bk] = fitting.fit(R["zf"], R["nuf"], blk, loc_cols=har, loc_signs=[0] * nh, scale_cols=vf).total
        base_f = _bc[("f",) + _bk]
        g = (fitting.fit(R["zf"], R["nuf"], blk, loc_cols=har + [(bars, one)], loc_signs=[0] * nh + [sg],
                   scale_cols=vf).total - base_f
             + fitting.fit(R["zr"], R["nur"], blk, loc_cols=har + [(bars, one)], loc_signs=[0] * nh + [0],
                     scale_cols=vr).total - base_r)
    return g - _cost(l_struct, (prog["state"].split("_")[0], prog["side"], ker, prog["w_post"]))


def statex_family(s, zr, nur, zf, nuf, blk, nblk, valid, cfg, svars_fn=state_variables):
    """zr, zf = the residuals LEFT after the clock and periodic actors (a non-daily cycle left in the residual would
    make the whole-day-shift null miscalibrated: a 7-day shift realigns a 14-hour cycle)."""
    nur = np.where(np.isfinite(nur), nur, 5.0)
    nuf = np.where(np.isfinite(nuf), nuf, 5.0)
    zfs = np.where(np.isfinite(zf), zf, 0.0)
    cz = np.r_[0.0, np.cumsum(zfs)]
    n = zr.size
    har = []
    for w in HAR:
        v = np.full(n, np.nan)
        v[w:] = cz[w:n] - cz[:n - w]
        idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
        har.append((idx, v[idx]))
    R = {"zr": zr, "nur": nur, "zf": zf, "nuf": nuf, "har": har}
    if cfg.get("vol_rival"):                               # + past-only volatility rival
        R["vol_r"], R["vol_f"] = vol_har(zr, blk), vol_har(zf, blk)
    R["zr_res"] = fitting.adjusted_z(zr, fitting.fit(zr, nur, blk, loc_cols=har, loc_signs=[0] * len(har),
                                         scale_cols=R.get("vol_r", [])))
    R["zf_res"] = fitting.adjusted_z(zf, fitting.fit(zf, nuf, blk, loc_cols=har, loc_signs=[0] * len(har),
                                         scale_cols=R.get("vol_f", [])))
    R["Ar"], R["Af"] = screen_arrays(R["zr_res"], nur), screen_arrays(R["zf_res"], nuf)
    GRID["levels"] = tuple(cfg.get("statex_levels", LEVELS))      # defaults = the standard grid
    GRID["wposts"] = tuple(cfg.get("statex_wposts", (6, 24, 72)))
    GRID["own_vol_background"] = bool(cfg.get("own_vol_background"))
    svars = svars_fn(s, zr, zf)
    if cfg.get("statex_v5_states"):                        # drawdown from the rolling max + decayed flow
        svars.update(extra_states(s))
    if cfg.get("statex_shock_states"):                     # signed
        svars["ZF1"] = np.r_[np.nan, np.asarray(zf, float)[:-1]]     # flow / return SHOCK of the previous bar
        svars["ZR1"] = np.r_[np.nan, np.asarray(zr, float)[:-1]]     # (B* residual; the state at t uses bars < t)
    if cfg.get("statex_flow_oi_states"):                  # volume shock + OI change
        svars.update(flow_oi_states(s, blk, nblk))        # beyond the generic flow-OI accounting link
    if cfg.get("statex_short_states"):                    # short-horizon generic triggers
        svars.update(short_states(s))
    if cfg.get("statex_absflow") and "ZF1" in svars:          # |previous-bar flow shock|
        svars["ABSF1"] = np.abs(np.asarray(svars["ZF1"], float))
    for _b in cfg.get("statex_clockfund") or ():              # funding-gated copies
        if _b in svars:
            svars["CF_" + _b] = svars[_b]
    for k in cfg.get("statex_exclude", ()):               # state names excluded; default: none
        svars.pop(k, None)
    l_struct = 1.0 + math.log2(len(statex_programs(svars)))
    if cfg.get("prior_corpus") is not None:                # class prior from the library corpus
        from . import priors
        pri = priors.ClassPrior([tuple(c) for c in cfg["prior_corpus"]], {"STATE-X": 150})
        flat_sx = l_struct                                # redistribution relative to the flat code
        l_struct = lambda key: pri.relative_bits(("STATE-X",) + tuple(key[:3]) + (int(key[3]),), flat_sx)  # noqa: E731
    top = [] if cfg.get("select_exact") else None
    if cfg.get("info_rival"):                             # used by statex_exact only
        R.update({"info_rival": True, "svars": svars, "nblk": nblk})
    val, prog = statex_best(svars, s, R, blk, nblk, valid, l_struct, top)
    nulls = []
    rng_days = np.random.default_rng(cfg["seed_x"] + 7)
    a_f = cfg["alpha"] / len(cfg["families"])
    exact_pre = None
    if cfg.get("reach_fix") and top is None and prog is not None:   # EXACT FIRST: acceptance needs
        exact_pre = statex_exact(prog, R, blk, l_struct)              # exact > 0; if not, the null is skipped
    exact_in_null = bool(cfg.get("statex_exact_in_null")) and bool(cfg.get("reach_fix")) and top is not None
    obs_ex = None
    if exact_in_null:                                    # statistic = max exact among screened top-K
        obs_ex = [(statex_exact(c[2], R, blk, l_struct), c) for c in sorted(top or [], reverse=True)]
    obs_stat = max([e for e, _ in obs_ex], default=-1e9) if obs_ex is not None else None
    if cfg.get("reach_fix"):                            # reachable sequential null
        from . import sequential_null

        def _draw(j):
            sh = int(rng_days.integers(7, 61)) * 288
            sv2 = {k: np.roll(v, sh) for k, v in svars.items()}
            if exact_in_null:       # same exact selection inside every null draw
                t2 = []
                statex_best(sv2, s, R, blk, nblk, valid, l_struct, t2)
                return {"S": max([statex_exact(c[2], R, blk, l_struct) for c in t2], default=-1e9)}
            return {"S": statex_best(sv2, s, R, blk, nblk, valid, l_struct)[0]}
        obs = obs_stat if exact_in_null else (val if (np.isfinite(val) and (exact_pre is None or exact_pre > 0)) else -1e9)
        vals, taus, _, _, _ = sequential_null.run({"S": obs}, _draw, a_f, need_positive=True)
        nm, tau = vals["S"], taus["S"]
    else:
        for _ in range(cfg["n_null_statex"]):
            sh = int(rng_days.integers(7, 61)) * 288
            sv2 = {k: np.roll(v, sh) for k, v in svars.items()}
            nulls.append(statex_best(sv2, s, R, blk, nblk, valid, l_struct)[0])
        nm = np.array(nulls)
        tau = float(np.quantile(nm, 1.0 - a_f)) if nm.size else float("inf")
    exact = exact_pre if exact_pre is not None else (statex_exact(prog, R, blk, l_struct) if prog is not None else None)
    sel = None
    if top is not None:                                    # every candidate whose SCREEN beats the family
        if exact_in_null:                                  # candidates = full screened top-K, exact-scored
            sel = [{"screen": c[0], "exact": e, "program": {k: v for k, v in c[2].items() if k not in ("bars", "dirs")}}
                   for e, c in sorted(obs_ex or [], reverse=True)]
            if obs_ex:
                e_best, c_best = max(obs_ex, key=lambda t: t[0])
                val, prog, exact = c_best[0], c_best[2], e_best
        else:
            cands = sorted([c for c in top if c[0] > tau and c[0] > 0], reverse=True)   # null maximum is significant
            ex = [(statex_exact(c[2], R, blk, l_struct), c) for c in cands]           # at the family level; pick the
            sel = [{"screen": c[0], "exact": e, "program": {k: v for k, v in c[2].items() if k != "bars"}}  # best EXACT
                   for e, c in ex]
            if ex:
                e_best, c_best = max(ex, key=lambda t: t[0])
                if e_best > (exact if exact is not None else -np.inf):
                    val, prog, exact = c_best[0], c_best[2], e_best
    if exact_in_null and obs_ex:
        acc = bool(exact is not None and exact > tau and exact > 0)
        p_obs = exact
    else:
        acc = bool(prog is not None and val > tau and val > 0 and exact is not None and exact > 0)
        p_obs = val
    return {"alpha_family": a_f, "tau": tau, "n_null": int(nm.size), "exact_selection": sel,
            "l_struct": "class prior" if callable(l_struct) else l_struct,
            "best": None if prog is None else dict({k: v for k, v in prog.items() if k not in ("bars", "dirs")},
                                                    vol_rival=bool(cfg.get("vol_rival"))),
            "I_screen": float(val), "I_exact": exact,
            "p": float((1 + np.sum(nm >= p_obs)) / (1 + nm.size)) if nm.size else None, "accepted": acc}

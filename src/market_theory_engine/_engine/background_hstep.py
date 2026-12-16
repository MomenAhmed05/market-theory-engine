"""B* multi-step variance. This module re-runs the B1MT recursion of the baseline ladder (daytype=True,
tgas=True) step by step and adds the closed-form mean reversion of its score-driven t-GARCH (Beta-t-GARCH):
    h_t = omega + alpha w_t d_t^2 + beta h_{t-1},  w = (nu+1)/(nu-2+d^2/h), d^2/h = z^2, z ~ t_nu (sig is the t SCALE)
    E[w d^2 | past] = c(nu) h,  c(nu) = E[(nu+1) z^2 / (nu-2+z^2)] (numerical; c(5) = 1.3508, NOT 1)
    -> E[h_{t+k}] = v + p^k (h_t - v),  p = alpha c(nu) + beta,  v = omega / (1 - p)
    (p >= 1: no mean reversion, E[h_{t+k}] = h_t + k omega, upper bound used)
Variance of bar t = sv_t^2 h_t nu / (nu - 2); sv = the block's time-of-day x day-type seasonal scale (calendar of the
future bars is known). Forecast made with information up to bar p-1 (same timing as the 1-step model: the 1-step
variance of bar p times h for bars p+1..p+h):  V_h(p) = nu/(nu-2) * sum_{k=1..h} sv_{p+k}^2 E[h_{p+k}],  E[h_{p+k}]
from h_p. Optional per-bar log-scale effects kap (accepted programs) multiply each future bar's variance by
exp(2 kap_{p+k}). B2T members (B1MT + boosted 1-step correction): the h-step sum follows the B1MT path (the boosted
correction has no multi-step form; disclosed). ASSERTION: the re-run 1-step sig equals run_b1m's own sig
(rel. 1e-9) - a faithful copy or nothing."""
import numpy as np


def _c(nu):
    from scipy import integrate, stats
    val, _ = integrate.quad(lambda z: (nu + 1.0) * z * z / (nu - 2.0 + z * z) * stats.t.pdf(z, nu), -np.inf, np.inf)
    return float(val)


def _wsum(a, w):
    """out[i] = sum_{k=1..len(w)} a[i+k] * w[k-1] (zero beyond the end)."""
    n, H = a.size, w.size
    pad = np.concatenate([a, np.zeros(H)])
    out = np.zeros(n)
    for k in range(1, H + 1):
        out += pad[k:k + n] * w[k - 1]
    return out


def hstep(s, member="B1MT", H=(12, 288), kap=None):
    """Returns ({h: V_h on the s grid (bps^2)}, info). s = engine world dict (WP.load_world / run_worlds._full)."""
    from . import background_ladder
    from . import background_models
    F = background_models.factor_arrays(s, "S-B", "r", min_win=12, long_ret=member.endswith("L"))
    ref = background_models.run_b1m(F, daytype=True, tgas=True)                    # the engine's own B1MT (assertion reference)
    x, blk, bins, idx = F["x"], F["blk"], F["bin"], F["idx"]
    D = np.column_stack([F["D"], F["lags"], F["lm"]])
    dt = background_ladder.daytype(F["dow"])
    n = x.size
    kp = np.zeros(n) if kap is None else np.nan_to_num(np.asarray(kap, float)[idx])
    sig1 = np.full(n, np.nan)
    V = {h: np.full(n, np.nan) for h in H}
    start = None
    for b in background_ladder._blocks(blk):
        tr, te = np.flatnonzero(blk < b), np.flatnonzero(blk == b)
        if tr.size < 288:                             # [ANY BAR SIZE] the same skip as run_b1m (a block with too
            continue                                  # few past bars is unscored; coarse bars hit it at the start)
        coef = background_models._huber(D[tr], x[tr])
        loc = D @ coef
        win = tr[blk[tr] >= b - background_ladder.W_WEEKS] if b >= background_ladder.W_MIN_BLOCKS else tr
        tab = background_ladder.seasonal_w(x[win] - loc[win], bins[win], dt[win])
        sv = tab[dt, bins]
        w0 = tr[max(0, tr.size - background_ladder.GARCH_CAP)]
        iw = np.arange(w0, tr[-1] + 1)
        g = background_models.fit_tgas((x[iw] - loc[iw]) / sv[iw], start)
        start = g["raw"]
        ir = np.arange(w0, te[-1] + 1)
        hh = background_models.tgas_h((x[ir] - loc[ir]) / sv[ir], g["mu"], g["omega"], g["alpha"], g["beta"], g["nu"], g["h0"])
        h_te = hh[te - w0]
        sig1[te] = sv[te] * np.sqrt(h_te)
        om, nu = g["omega"], g["nu"]
        p = g["alpha"] * _c(nu) + g["beta"]
        vfac = nu / max(nu - 2.0, 1e-6)
        a = (sv ** 2) * np.exp(2.0 * kp)                              # future-bar seasonal x program scale
        for Hh in H:
            ks = np.arange(1, Hh + 1, dtype=float)
            if p < 1.0:
                v = om / (1.0 - p)
                s_one = _wsum(a, np.ones(Hh))                         # sum a_{i+k}
                s_pk = _wsum(a, p ** ks)                              # sum a_{i+k} p^k
                V[Hh][te] = vfac * (v * s_one[te] + s_pk[te] * (h_te - v))
            else:                                                     # IGARCH edge: E[h_{t+k}] = h_t + k omega
                V[Hh][te] = vfac * (_wsum(a, np.ones(Hh))[te] * h_te + _wsum(a, ks * om)[te])
    ok = np.isfinite(ref["sig"]) & np.isfinite(sig1)
    rel = float(np.nanmax(np.abs(sig1[ok] / ref["sig"][ok] - 1.0))) if ok.any() else 0.0
    assert rel <= 1e-9, f"B1MT re-run differs from run_b1m (max rel {rel:.3e}): not a faithful copy"
    out = {}
    nn = len(s["ts"])
    for Hh in H:
        g = np.full(nn, np.nan)
        g[idx] = V[Hh]
        out[Hh] = g
    return out, {"max_rel_sig_vs_run_b1m": rel, "member": member}

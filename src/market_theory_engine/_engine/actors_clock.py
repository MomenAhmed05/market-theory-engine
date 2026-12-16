# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false
"""Clock-actor families on return-only 5-minute streams and the circular-rotation null.

Family: {FUNDING, KHOURLY(8, offset 0..95)} x ALWAYS x {PRICE(+), PRICE(-), REVERSAL(w_pre 5/15/30/60)} x
w_post {1, 3, 6} = 1,746 actors. The tick is a valid scored bar at the clock time; the episode is the tick
plus the next w_post - 1 valid bars. PRICE(s): column s. REVERSAL(w_pre): column R = -sum_{j=1..w_pre}
r_{t0-j} (all w_pre bars before the tick must be coded, else there is no tick), repeated over the episode;
scaled by its RMS over nonzero entries on bars before the block, which equals fitting gamma = beta / RMS_b
with prior N(0, 1 / RMS_b^2) on the raw column. MAP refit at each block start (Newton/Fisher, warm start,
tolerance 1e-12), sums by the partial-fraction series with a direct-sum fallback (error checked by unit
test). PRICE signs use the sign-consistency rule; REVERSAL is unsigned. Gains in bits; G = gain - L_struct.

Rotation null: within each scored UTC day, the standardised residuals at the day's scored bars are rotated
circularly by an independent offset u_d uniform in {12 .. L_d - 12} (L_d = number of scored bars; 12..276
on a complete day). Clock labels and support stay fixed; placebo raw values r' = mu + sigma * z' feed the
REVERSAL columns."""
import math

import numpy as np
from numba import njit

W_POST = (1, 3, 6)
W_PRE = (5, 15, 30, 60)
KERNELS = ("PRICE+", "PRICE-") + tuple(f"REVERSAL{w}" for w in W_PRE)
CLOCKS = ("FUNDING",) + tuple(f"K8_{o}" for o in range(96))


def n_grammar_r_only():
    """Legal single actors of an r-only 5-min stream (S-C perp; S-N2 spot by the declared exception)."""
    calendar = 288 + sum(k * 12 for k in (1, 2, 4, 8, 12, 24)) + 2 * 5 * 288 + 5 * 288 + 1
    thresholds = 2 * 3 * 2 * 3                    # drawdown, rv (cumflow needs f: not in the coded stream)
    kernels = (2 + 4 + 1) * 3                     # PRICE+-, REVERSAL x4, VOL; x w_post
    return calendar * (1 + thresholds) * kernels + thresholds * kernels


N_GRAMMAR_R = n_grammar_r_only()
L_STRUCT_SINGLE = 1.0 + math.log2(N_GRAMMAR_R)


SERIES_K = 14          # truncation error per entry <= (nu+1) rho^15 / (|w| (1 - rho)) ~ 3e-11 at rho = 0.2
SERIES_RHO = 0.2


@njit(cache=True)
def _add_entry(c, z, x, nu, gc, K):
    """Add one entry's series coefficients around the centre gc; returns |w'| / |x| (inf if x == 0)."""
    a = math.sqrt(nu)
    w = complex(z - gc * x, -a)
    inv = 1.0 / w
    pw = inv
    xp = x
    for j in range(K):
        c[j] += (nu + 1.0) * xp * pw.real
        pw *= inv
        xp *= x
    return abs(w) / abs(x) if x != 0.0 else 1e300


@njit(cache=True)
def _fit_general(zz, xx, vv, bb, rms2, nblk):
    """gamma[b] = argmax sum_{bb<b} log t_nu(z - gamma x) - gamma^2 rms2[b] / 2 (raw column x).
    Score sums by the partial-fraction series in delta = gamma - gc around a centre gc, valid while
    |delta| <= SERIES_RHO * min_k |w'_k| / |x_k|; the centre is moved to the current estimate (sums
    recomputed over all past entries) whenever the estimate leaves that radius."""
    m = zz.size
    K = SERIES_K
    gam = np.zeros(nblk)
    if m == 0:
        return gam
    c = np.zeros(K)
    big = np.empty(m, np.int64)              # entries with |x| > 3 x running RMS: summed directly
    nbig = 0
    small = np.zeros(m, np.bool_)
    fi = 0.0
    cur = 0.0
    gc = 0.0
    rmin = 1e300
    p = 0
    for b in range(nblk):
        thr = 3.0 * math.sqrt(rms2[b])
        while p < m and bb[p] < b:
            if abs(xx[p]) > thr:
                big[nbig] = p
                nbig += 1
            else:
                small[p] = True
                rr = _add_entry(c, zz[p], xx[p], vv[p], gc, K)
                if rr < rmin:
                    rmin = rr
            fi += (vv[p] + 1.0) / (vv[p] + 3.0) * xx[p] * xx[p]
            p += 1
        if p == 0:
            continue
        prior = rms2[b]
        for _ in range(60):
            if abs(cur - gc) > SERIES_RHO * rmin:          # re-centre the series at the current estimate
                gc = cur
                c[:] = 0.0
                rmin = 1e300
                for k in range(p):
                    if small[k]:
                        rr = _add_entry(c, zz[k], xx[k], vv[k], gc, K)
                        if rr < rmin:
                            rmin = rr
            d = cur - gc
            g = -cur * prior
            h = -prior
            bp = 1.0
            for j in range(K):
                g += c[j] * bp
                if j + 1 < K:
                    h += (j + 1) * c[j + 1] * bp
                bp *= d
            for i in range(nbig):
                k = big[i]
                u = zz[k] - cur * xx[k]
                nu = vv[k]
                dd = nu + u * u
                g += (nu + 1.0) * u / dd * xx[k]
                h -= (nu + 1.0) * (nu - u * u) / (dd * dd) * xx[k] * xx[k]
            step = g / (-h) if h < 0 else g / (fi + prior)
            cur += step
            if abs(step) < 1e-12:
                break
        gam[b] = cur
    return gam


@njit(cache=True)
def _logt(u, nu):
    return -(nu + 1.0) / 2.0 * math.log1p(u * u / nu)


@njit(cache=True)
def _episode_bars(ticks, valid, w_post, n):
    bars = np.empty(ticks.size * w_post, np.int64)
    tk = np.empty(ticks.size * w_post, np.int64)
    m = 0
    for i in range(ticks.size):
        t = ticks[i]
        bars[m] = t
        tk[m] = t
        m += 1
        rem = w_post - 1
        u = t + 1
        while rem > 0 and u < n:
            if valid[u]:
                bars[m] = u
                tk[m] = t
                m += 1
                rem -= 1
            u += 1
    return bars[:m], tk[:m]


@njit(cache=True)
def _reversal(cs, cn, t0, w):
    """-sum of r over bars t0-w .. t0-1 from prefix sums (cs: sum with NaN as 0, cn: count of finite);
    NaN unless all w bars are coded."""
    if t0 - w < 0 or cn[t0] - cn[t0 - w] != w:
        return np.nan
    return -(cs[t0] - cs[t0 - w])

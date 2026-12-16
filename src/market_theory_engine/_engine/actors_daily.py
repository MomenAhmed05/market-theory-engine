# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false
"""Clock families on return-only ladder streams: daily local-time clocks and dated-event clocks (oracle),
kernels PRICE(+), PRICE(-), REVERSAL(w_pre 1/3/6/12 bars), VOL (log-scale shift); w_post 1/3/6 bars.

A clock is a boolean tick mask over the grid. The tick is a valid scored bar where the mask is true; the
episode is the tick plus the next w_post - 1 valid bars. Location kernels use the series MAP fit of
actors_clock (exact to 1e-8); VOL: p = t_nu(z e^-g) e^-g, gamma ~ N(0, 1) MAP by Newton (concave) refit at
each block start on past episode bars. PRICE signs use the sign-consistency rule; VOL and REVERSAL are
unsigned. Gains in bits; G = gain - L_struct, where L_struct = 1 + log2 N (N = legal single actors of a
return-only stream without funding clocks). Rotation null: within each UTC day the scored residuals are
rotated as in actors_clock.ClockContext.rotate."""
import math

import numpy as np
from numba import njit, prange

from .actors_clock import _fit_general, _logt

W_POST = (1, 3, 6)
W_PRE = (1, 3, 6, 12)
KERNELS = ("PRICE+", "PRICE-") + tuple(f"REVERSAL{w}" for w in W_PRE) + ("VOL",)
N_GRAMMAR = (288 + sum(k * 12 for k in (1, 2, 4, 8, 12, 24)) + 2 * 5 * 288 + 5 * 288) * 37 * 21 + 36 * 21
L_STRUCT_SINGLE = 1.0 + math.log2(N_GRAMMAR)
INV2 = 1.0 / math.log(2.0)


@njit(cache=True)
def _fit_vol(zz, vv, bb, nblk):
    gam = np.zeros(nblk)
    cur = 0.0
    p = 0
    m = zz.size
    for b in range(nblk):
        while p < m and bb[p] < b:
            p += 1
        if p == 0:
            continue
        for _ in range(50):
            g = -cur
            h = -1.0
            e2 = math.exp(-2.0 * cur)
            for k in range(p):
                u2 = zz[k] * zz[k] * e2
                nu = vv[k]
                d = nu + u2
                g += (nu + 1.0) * u2 / d - 1.0
                h -= 2.0 * (nu + 1.0) * nu * u2 / (d * d)
            step = -g / h
            step = max(-1.0, min(1.0, step))       # damped Newton (exact-zero returns in thin hours)
            cur = max(-10.0, min(10.0, cur + step))
            if abs(step) < 1e-10:
                break
        gam[b] = cur
    return gam


@njit(cache=True)
def _clock_one(ticks, valid, z, nu, cs, cn, blk, nblk, wposts, wpres):
    n = z.size
    nk = 3 + wpres.size
    out = np.zeros((wposts.size, nk))
    for wi in range(wposts.size):
        w = wposts[wi]
        m = 0
        zz = np.empty(ticks.size * w)
        vv = np.empty(ticks.size * w)
        bb = np.empty(ticks.size * w, np.int64)
        tt = np.empty(ticks.size * w, np.int64)
        for i in range(ticks.size):
            t = ticks[i]
            rem = w
            u = t
            while rem > 0 and u < n:
                if valid[u]:
                    if np.isfinite(z[u]) and blk[u] >= 0:
                        zz[m] = z[u]
                        vv[m] = nu[u]
                        bb[m] = blk[u]
                        tt[m] = t
                        m += 1
                    rem -= 1
                u += 1
        zz, vv, bb, tt = zz[:m], vv[:m], bb[:m], tt[:m]
        one = np.ones(m)
        rms1 = np.ones(nblk)
        gp = _fit_general(zz, one, vv, bb, rms1, nblk)
        for k in range(m):
            g = (_logt(zz[k] - gp[bb[k]], vv[k]) - _logt(zz[k], vv[k])) * INV2
            if gp[bb[k]] > 0:
                out[wi, 0] += g
            elif gp[bb[k]] < 0:
                out[wi, 1] += g
        for ri in range(wpres.size):
            wp = wpres[ri]
            xx = np.empty(m)
            for k in range(m):
                t0 = tt[k]
                if t0 - wp < 0 or cn[t0] - cn[t0 - wp] != wp:
                    xx[k] = np.nan
                else:
                    xx[k] = -(cs[t0] - cs[t0 - wp])
            keep = np.isfinite(xx)
            z2, x2, v2, b2 = zz[keep], xx[keep], vv[keep], bb[keep]
            rms2 = np.ones(nblk)
            ssum = 0.0
            scnt = 0
            p = 0
            for b in range(nblk):
                while p < x2.size and b2[p] < b:
                    if x2[p] != 0.0:
                        ssum += x2[p] * x2[p]
                        scnt += 1
                    p += 1
                rms2[b] = ssum / scnt if (scnt > 0 and ssum > 0.0) else 1.0   # all-zero column -> unit prior (no 0/0)
            gr = _fit_general(z2, x2, v2, b2, rms2, nblk)
            for k in range(z2.size):
                out[wi, 2 + ri] += (_logt(z2[k] - gr[b2[k]] * x2[k], v2[k]) - _logt(z2[k], v2[k])) * INV2
        gv = _fit_vol(zz, vv, bb, nblk)
        for k in range(m):
            gg = gv[bb[k]]
            u = zz[k] * math.exp(-gg)
            out[wi, nk - 1] += (_logt(u, vv[k]) - gg - _logt(zz[k], vv[k])) * INV2
    return out


@njit(cache=True, parallel=True)
def _family(tick_lists, tick_ptr, valid, z, nu, rraw, blk, nblk, wposts, wpres):
    n = rraw.size
    cs = np.zeros(n + 1)
    cn = np.zeros(n + 1, np.int64)
    for t in range(n):
        fin = np.isfinite(rraw[t])
        cs[t + 1] = cs[t] + (rraw[t] if fin else 0.0)
        cn[t + 1] = cn[t] + (1 if fin else 0)
    nc = tick_ptr.size - 1
    res = np.zeros((nc, wposts.size, 3 + wpres.size))
    for c in prange(nc):
        res[c] = _clock_one(tick_lists[tick_ptr[c]:tick_ptr[c + 1]], valid, z, nu, cs, cn, blk, nblk, wposts, wpres)
    return res


class DailyContext:
    """Fixed inputs of one return-only stream, its fitted baseline (r factor) and a list of clocks."""

    def __init__(self, s, base_r, clocks, bars_per_day=288, w_pre=W_PRE, w_post=W_POST, rot=(12, 12), min_day=25,
                 l_struct=None):
        """Defaults = 5-min ladder streams. FX S-A (control A'): bars_per_day 780 (London 07:00-19:59 1-min bars),
        w_pre (5, 15, 30, 60), w_post (1, 5, 15), rot (60, 60), min_day 300, l_struct = 1 + log2 N_FX."""
        self.bpd, self.rot, self.min_day = bars_per_day, rot, min_day
        self.kernels = ("PRICE+", "PRICE-") + tuple(f"REVERSAL{w}" for w in w_pre) + ("VOL",)
        self.l_struct = L_STRUCT_SINGLE if l_struct is None else l_struct
        blk0 = np.asarray(s["block"], np.int64)
        self.blk = np.where(s["presample"], -1, blk0 - blk0[~s["presample"]].min()).astype(np.int64)
        self.nblk = int(self.blk.max()) + 1
        self.valid = np.asarray(s["valid"], np.bool_)
        self.n = self.blk.size
        self.z = np.asarray(base_r["z"], np.float64)
        self.nu = np.where(np.isfinite(base_r["nu"]), base_r["nu"], 5.0).astype(np.float64)
        self.mu = np.asarray(base_r["mu"], np.float64)
        self.sig = np.asarray(base_r["sig"], np.float64)
        self.scored = np.isfinite(self.z) & (self.blk >= 0)
        self.r = np.asarray(s["r"], np.float64)
        self.names = [c[0] for c in clocks]
        lists = [np.flatnonzero(np.asarray(c[1], bool) & self.valid & self.scored) for c in clocks]
        self.tick_ptr = np.r_[0, np.cumsum([x.size for x in lists])].astype(np.int64)
        self.ticks = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
        self.wposts = np.array(w_post, np.int64)
        self.wpres = np.array(w_pre, np.int64)

    def actors(self):
        return [(c, k, int(wp)) for c in self.names for k in self.kernels for wp in self.wposts]

    def search(self, z=None, rraw=None):
        z = self.z if z is None else z
        rraw = self.r if rraw is None else rraw
        res = _family(self.ticks, self.tick_ptr, self.valid, z, self.nu, rraw, self.blk, self.nblk,
                      self.wposts, self.wpres)
        return res.transpose(0, 2, 1).reshape(-1) - self.l_struct

    def rotate(self, seed):
        rng = np.random.default_rng(seed)
        z2 = self.z.copy()
        bpd, (lo, hi) = self.bpd, self.rot
        for d in range(self.n // bpd):
            idx = np.flatnonzero(self.scored[d * bpd:(d + 1) * bpd]) + d * bpd
            n_day = idx.size
            if n_day < max(self.min_day, lo + hi + 1):
                continue
            z2[idx] = np.roll(self.z[idx], int(rng.integers(lo, n_day - hi + 1)))
        r2 = np.where(self.scored, self.mu + self.sig * z2, self.r)
        return z2, r2


LOCAL_ZONES = ("NY", "LON")                  # local-time clock zones (s['tod_NY'], ...)


def daily_clocks(s, min_share=0.5):
    """DAILY(local 5-min bin) clocks for the bins traded on at least min_share of scored local days. + local-time clocks 'NY_HH:MM' / 'LON_HH:MM' (DST-aware: the UTC tick moves by 1 h at each DST change)
    when s carries the zone bins; a local clock whose ticks equal a UTC clock's ticks (no DST change in the span) is
    dropped (same program, already in the menu). UTC clocks use s['tod_UTC'] when present (s['tod'] may hold the
    background's zone bins)."""
    sc = ~s["presample"]
    days = np.unique(s["local_date"][sc & s["valid"]]).size   # days WITH data (cross-fit halves mask months)
    tod_u = s.get("tod_UTC", s["tod"])
    out = []
    for b in range(288):
        m = (tod_u == b) & s["valid"] & sc
        if np.unique(s["local_date"][m]).size >= min_share * days:
            out.append((f"DAILY_{b // 12:02d}:{(b % 12) * 5:02d}", tod_u == b))
    if all(f"tod_{z}" in s for z in LOCAL_ZONES):
        seen = {np.flatnonzero(mk & sc).tobytes() for _, mk in out}
        for z in LOCAL_ZONES:
            tz = s[f"tod_{z}"]
            for b in range(288):
                mk = tz == b
                m = mk & s["valid"] & sc
                key = np.flatnonzero(mk & sc).tobytes()
                if key in seen or np.unique(s["local_date"][m]).size < min_share * days:
                    continue
                seen.add(key)
                out.append((f"{z}_{b // 12:02d}:{(b % 12) * 5:02d}", mk))
    return out

"""Zero-global unified discovery families for Market Theory Engine.

Implements:
  - CLOCK-LOC / CLOCK-VOL / CLOCK-FLOC (UTC + DST-aware NY/LON + weekday/gotobi masks + HierClassPrior)
  - CLOCK-SIGNED (opening/trailing FLOW or RET sign, day-type rival, within-day rotation null)
  - CLOCK-RET (trailing return sign at clock slot, trend-flow rival, whole-day shift null)
  - PERIODIC (non-divisor cycles 1h..48h on post-clock residuals)
  - DATED (FIRST_FRIDAY, LAST_BUSINESS_DAY, DATED_COL; LOC and VOL kernels!)
  - STATE-X (compositional states, HAC LRV screening, HAR flow+vol+const rivals, split-null per class)
"""
from __future__ import annotations

import heapq
import json
import math
import pathlib
import zlib

import numpy as np
from numba import njit
import pandas as pd

from ..config import EngineConfig
from ..stream import MarketStream
from . import fitting, nulls
from .program import _zone_daysets

DAY = 288
LN2 = math.log(2.0)
INV2 = 1.0 / LN2

# ---------------------------------------------------------------------------
# Numba kernels for daily clock search
# ---------------------------------------------------------------------------
SERIES_K = 14
SERIES_RHO = 0.2


@njit(cache=True, nogil=True)
def _logt(u: float, nu: float) -> float:
    return -(nu + 1.0) / 2.0 * math.log1p(u * u / nu)


@njit(cache=True, nogil=True)
def _add_entry(c: np.ndarray, z: float, x: float, nu: float, gc: float, K: int) -> float:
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


@njit(cache=True, nogil=True)
def _fit_general(zz: np.ndarray, xx: np.ndarray, vv: np.ndarray, bb: np.ndarray, rms2: np.ndarray, nblk: int) -> np.ndarray:
    m = zz.size
    K = SERIES_K
    gam = np.zeros(nblk)
    if m == 0:
        return gam
    c = np.zeros(K)
    big = np.empty(m, np.int64)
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
            if abs(cur - gc) > SERIES_RHO * rmin:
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


@njit(cache=True, nogil=True)
def _fit_vol(zz: np.ndarray, vv: np.ndarray, bb: np.ndarray, nblk: int) -> np.ndarray:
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
            step = max(-1.0, min(1.0, -g / h))
            cur = max(-10.0, min(10.0, cur + step))
            if abs(step) < 1e-10:
                break
        gam[b] = cur
    return gam


@njit(cache=True, nogil=True)
def _episode_bars_njit(ticks: np.ndarray, valid: np.ndarray, w_post: int, n: int) -> tuple[np.ndarray, np.ndarray]:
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


@njit(cache=True, nogil=True)
def _reversal_njit(cs: np.ndarray, cn: np.ndarray, t0: int, w: int) -> float:
    if t0 - w < 0 or cn[t0] - cn[t0 - w] != w:
        return np.nan
    return -(cs[t0] - cs[t0 - w])


@njit(cache=True, nogil=True)
def _clock_one(
    ticks: np.ndarray,
    valid: np.ndarray,
    z: np.ndarray,
    nu: np.ndarray,
    cs: np.ndarray,
    cn: np.ndarray,
    blk: np.ndarray,
    nblk: int,
    wposts: np.ndarray,
    wpres: np.ndarray,
    bar_lo: int,
    bar_hi: int,
) -> np.ndarray:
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
            if t < bar_lo or t >= bar_hi:
                continue
            rem = w
            u = t
            while rem > 0 and u < n and u < bar_hi:
                if valid[u]:
                    if np.isfinite(z[u]) and blk[u] >= 0:
                        zz[m] = z[u]
                        vv[m] = nu[u]
                        bb[m] = blk[u]
                        tt[m] = t
                        m += 1
                    rem -= 1
                u += 1
        if m == 0:
            continue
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
            cnt_f = 0
            for k in range(m):
                t0 = tt[k]
                if t0 - wp < 0 or cn[t0] - cn[t0 - wp] != wp:
                    xx[k] = np.nan
                else:
                    xx[k] = -(cs[t0] - cs[t0 - wp])
                    cnt_f += 1
            if cnt_f == 0:
                continue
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
                rms2[b] = ssum / scnt if (scnt > 0 and ssum > 0.0) else 1.0
            gr = _fit_general(z2, x2, v2, b2, rms2, nblk)
            for k in range(z2.size):
                out[wi, 2 + ri] += (_logt(z2[k] - gr[b2[k]] * x2[k], v2[k]) - _logt(z2[k], v2[k])) * INV2
        gv = _fit_vol(zz, vv, bb, nblk)
        for k in range(m):
            gg = gv[bb[k]]
            u = zz[k] * math.exp(-gg)
            out[wi, nk - 1] += (_logt(u, vv[k]) - gg - _logt(zz[k], vv[k])) * INV2
    return out


@njit(cache=True, nogil=True)
def _family_clock_njit(
    tick_lists: np.ndarray,
    tick_ptr: np.ndarray,
    valid: np.ndarray,
    z: np.ndarray,
    nu: np.ndarray,
    rraw: np.ndarray,
    blk: np.ndarray,
    nblk: int,
    wposts: np.ndarray,
    wpres: np.ndarray,
    bar_lo: int,
    bar_hi: int,
) -> np.ndarray:
    n = rraw.size
    cs = np.zeros(n + 1)
    cn = np.zeros(n + 1, np.int64)
    for t in range(n):
        fin = np.isfinite(rraw[t])
        cs[t + 1] = cs[t] + (rraw[t] if fin else 0.0)
        cn[t + 1] = cn[t] + (1 if fin else 0)
    nc = tick_ptr.size - 1
    res = np.zeros((nc, wposts.size, 3 + wpres.size))
    for c in range(nc):
        res[c] = _clock_one(
            tick_lists[tick_ptr[c] : tick_ptr[c + 1]],
            valid, z, nu, cs, cn, blk, nblk, wposts, wpres, bar_lo, bar_hi,
        )
    return res


@njit(cache=True, nogil=True)
def _fast_clock_accum_njit(
    z_u: np.ndarray,
    nu: np.ndarray,
    r_u: np.ndarray,
    blk: np.ndarray,
    v_idx: np.ndarray,
    dow_tod_v: np.ndarray,
    tod_ny_v: np.ndarray,
    tod_lon_v: np.ndarray,
    tod_u_v: np.ndarray,
    sp_masks_v: np.ndarray,
    has_wd: bool,
    has_ny: bool,
    has_lon: bool,
    bpd: int,
    wposts: np.ndarray,
    wpres: np.ndarray,
    p_lo: int,
    p_hi: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    nv = v_idx.size
    n = z_u.size
    nw = wposts.size
    nr = wpres.size
    kc = 4 + 2 * nr
    n_sp = sp_masks_v.shape[0]

    ok_v = np.zeros(nv, np.bool_)
    cpsi = np.zeros(nv + 1, np.float64)
    cinf = np.zeros(nv + 1, np.float64)
    cpsv = np.zeros(nv + 1, np.float64)
    cinv = np.zeros(nv + 1, np.float64)
    for p in range(nv):
        t = v_idx[p]
        zv = z_u[t]
        if blk[t] >= 0 and np.isfinite(zv):
            ok_v[p] = True
            nv_ = nu[t]
            if not np.isfinite(nv_):
                nv_ = 5.0
            zz = zv * zv
            den = nv_ + zz
            cpsi[p + 1] = cpsi[p] + (nv_ + 1.0) * zv / den
            cinf[p + 1] = cinf[p] + (nv_ + 1.0) / (nv_ + 3.0)
            cpsv[p + 1] = cpsv[p] + (nv_ + 1.0) * zz / den - 1.0
            cinv[p + 1] = cinv[p] + 2.0 * nv_ / (nv_ + 3.0)
        else:
            cpsi[p + 1] = cpsi[p]
            cinf[p + 1] = cinf[p]
            cpsv[p + 1] = cpsv[p]
            cinv[p + 1] = cinv[p]

    cs_r = np.zeros(n + 1, np.float64)
    cn_r = np.zeros(n + 1, np.int64)
    for t in range(n):
        rv = r_u[t]
        if np.isfinite(rv):
            cs_r[t + 1] = cs_r[t] + rv
            cn_r[t + 1] = cn_r[t] + 1
        else:
            cs_r[t + 1] = cs_r[t]
            cn_r[t + 1] = cn_r[t]

    inv_rms = np.zeros(nr, np.float64)
    ss_r = np.zeros(nr, np.float64)
    cc_r = np.zeros(nr, np.int64)
    for p in range(p_lo, p_hi):
        if not ok_v[p]:
            continue
        t = v_idx[p]
        for ri in range(nr):
            wpi = wpres[ri]
            if t >= wpi and (cn_r[t] - cn_r[t - wpi]) == wpi:
                rx = -(cs_r[t] - cs_r[t - wpi])
                ss_r[ri] += rx * rx
                cc_r[ri] += 1
    for ri in range(nr):
        if cc_r[ri] > 0 and ss_r[ri] > 0.0:
            inv_rms[ri] = 1.0 / math.sqrt(ss_r[ri] / cc_r[ri])

    m7 = np.zeros((nw, kc, 7 * bpd), np.float64) if has_wd else np.zeros((1, 1, 1), np.float64)
    mny = np.zeros((nw, kc, bpd), np.float64) if has_ny else np.zeros((1, 1, 1), np.float64)
    mlon = np.zeros((nw, kc, bpd), np.float64) if has_lon else np.zeros((1, 1, 1), np.float64)
    msp = np.zeros((nw, kc, n_sp, bpd), np.float64) if n_sp > 0 else np.zeros((1, 1, 1, 1), np.float64)

    xr = np.zeros(nr, np.float64)
    xr2 = np.zeros(nr, np.float64)
    for p in range(p_lo, p_hi):
        if not ok_v[p]:
            continue
        t = v_idx[p]
        for ri in range(nr):
            wpi = wpres[ri]
            ir = inv_rms[ri]
            if ir > 0.0 and t >= wpi and (cn_r[t] - cn_r[t - wpi]) == wpi:
                xv = -(cs_r[t] - cs_r[t - wpi]) * ir
                xr[ri] = xv
                xr2[ri] = xv * xv
            else:
                xr[ri] = 0.0
                xr2[ri] = 0.0
        k7 = dow_tod_v[p]
        kny = tod_ny_v[p]
        klon = tod_lon_v[p]
        ku = tod_u_v[p]
        for wi in range(nw):
            pe = p + wposts[wi]
            if pe > p_hi:
                pe = p_hi
            ps = cpsi[pe] - cpsi[p]
            im = cinf[pe] - cinf[p]
            psv = cpsv[pe] - cpsv[p]
            inv = cinv[pe] - cinv[p]
            if has_wd:
                m7[wi, 0, k7] += ps
                m7[wi, 1, k7] += im
                m7[wi, 2, k7] += psv
                m7[wi, 3, k7] += inv
            if has_ny:
                mny[wi, 0, kny] += ps
                mny[wi, 1, kny] += im
                mny[wi, 2, kny] += psv
                mny[wi, 3, kny] += inv
            if has_lon:
                mlon[wi, 0, klon] += ps
                mlon[wi, 1, klon] += im
                mlon[wi, 2, klon] += psv
                mlon[wi, 3, klon] += inv
            for ri in range(nr):
                c0 = 4 + 2 * ri
                c1 = c0 + 1
                xp = xr[ri] * ps
                xi = xr2[ri] * im
                if has_wd:
                    m7[wi, c0, k7] += xp
                    m7[wi, c1, k7] += xi
                if has_ny:
                    mny[wi, c0, kny] += xp
                    mny[wi, c1, kny] += xi
                if has_lon:
                    mlon[wi, c0, klon] += xp
                    mlon[wi, c1, klon] += xi
            for si in range(n_sp):
                if sp_masks_v[si, p] != 0:
                    msp[wi, 0, si, ku] += ps
                    msp[wi, 1, si, ku] += im
                    msp[wi, 2, si, ku] += psv
                    msp[wi, 3, si, ku] += inv
                    for ri in range(nr):
                        c0 = 4 + 2 * ri
                        c1 = c0 + 1
                        msp[wi, c0, si, ku] += xr[ri] * ps
                        msp[wi, c1, si, ku] += xr2[ri] * im

    return m7, mny, mlon, msp, cpsi, cinf, cpsv, cinv, cs_r, cn_r


@njit(cache=True, nogil=True)
def _rotate_within_day_njit(
    z: np.ndarray,
    scored: np.ndarray,
    bpd: int,
    lo: int,
    hi: int,
    min_day: int,
    u_rand: np.ndarray,
) -> np.ndarray:
    z2 = z.copy()
    n = z.size
    ndays = n // bpd
    idx = np.empty(bpd, np.int64)
    min_need = min_day if min_day >= lo + hi + 1 else lo + hi + 1
    for d in range(ndays):
        s0 = d * bpd
        nd = 0
        for j in range(bpd):
            if scored[s0 + j]:
                idx[nd] = s0 + j
                nd += 1
        if nd < min_need:
            continue
        span = (nd - hi + 1) - lo
        sh = lo + int(u_rand[d] * span)
        if sh >= lo + span:
            sh = lo + span - 1
        for k in range(nd):
            dst = k + sh
            if dst >= nd:
                dst -= nd
            z2[idx[dst]] = z[idx[k]]
    return z2


@njit(cache=True, nogil=True)
def _rotate_pair_njit(
    zr: np.ndarray,
    zf: np.ndarray,
    scored: np.ndarray,
    bpd: int,
    lo: int,
    hi: int,
    min_day: int,
    u_rand: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    a = zr.copy()
    b = zf.copy()
    n = zr.size
    ndays = n // bpd
    idx = np.empty(bpd, np.int64)
    min_need = min_day if min_day >= lo + hi + 1 else lo + hi + 1
    for d in range(ndays):
        s0 = d * bpd
        nd = 0
        for j in range(bpd):
            if scored[s0 + j]:
                idx[nd] = s0 + j
                nd += 1
        if nd < min_need:
            continue
        span = (nd - hi + 1) - lo
        sh = lo + int(u_rand[d] * span)
        if sh >= lo + span:
            sh = lo + span - 1
        for k in range(nd):
            dst = k + sh
            if dst >= nd:
                dst -= nd
            a[idx[dst]] = zr[idx[k]]
            b[idx[dst]] = zf[idx[k]]
    return a, b


@njit(cache=True, nogil=True)
def _periodic_props_njit(
    ok: np.ndarray,
    xp: np.ndarray,
    xv: np.ndarray,
    xf: np.ndarray,
    has_f: bool,
    periods: np.ndarray,
    k_prop: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = ok.size
    n_p = periods.size
    n_k = 3 if has_f else 2
    max_cand = n_p * n_k
    c_stat = np.empty(max_cand, np.float64)
    c_P = np.empty(max_cand, np.int64)
    c_ph = np.empty(max_cand, np.int64)
    c_kind = np.empty(max_cand, np.int64)
    c_sgn = np.empty(max_cand, np.int64)
    nc = 0
    sqrt_49 = math.sqrt(4.9)
    for pi in range(n_p):
        P = periods[pi]
        cc = np.zeros(P, np.float64)
        sp = np.zeros(P, np.float64)
        sv = np.zeros(P, np.float64)
        sf = np.zeros(P, np.float64) if has_f else np.zeros(1, np.float64)
        ph = 0
        for t in range(n):
            if ok[t]:
                cc[ph] += 1.0
                sp[ph] += xp[t]
                sv[ph] += xv[t]
                if has_f:
                    sf[ph] += xf[t]
            ph += 1
            if ph == P:
                ph = 0
        bp, bv, bf = -1.0, -1.0, -1.0
        jp, jv, jf = 0, 0, 0
        sgp, sgv, sgf = 1, 1, 1
        for j in range(P):
            c = cc[j] if cc[j] > 1.0 else 1.0
            sc = math.sqrt(c)
            vp = sp[j] / sc
            avp = abs(vp)
            if avp > bp:
                bp = avp
                jp = j
                sgp = 1 if vp > 0.0 else (-1 if vp < 0.0 else 0)
            vv = sv[j] / (sc * sqrt_49)
            avv = abs(vv)
            if avv > bv:
                bv = avv
                jv = j
                sgv = 1 if vv > 0.0 else (-1 if vv < 0.0 else 0)
            if has_f:
                vf = sf[j] / sc
                avf = abs(vf)
                if avf > bf:
                    bf = avf
                    jf = j
                    sgf = 1 if vf > 0.0 else (-1 if vf < 0.0 else 0)
        c_stat[nc], c_P[nc], c_ph[nc], c_kind[nc], c_sgn[nc] = bp, P, jp, 0, sgp
        nc += 1
        c_stat[nc], c_P[nc], c_ph[nc], c_kind[nc], c_sgn[nc] = bv, P, jv, 1, sgv
        nc += 1
        if has_f:
            c_stat[nc], c_P[nc], c_ph[nc], c_kind[nc], c_sgn[nc] = bf, P, jf, 2, sgf
            nc += 1
    order = np.argsort(-c_stat[:nc])
    m = k_prop if k_prop < nc else nc
    idx = order[:m]
    return c_stat[idx], c_P[idx], c_ph[idx], c_kind[idx], c_sgn[idx]


@njit(cache=True, nogil=True)
def _statex_score_shift_njit(
    sh: int,
    n: int,
    ep_ptr: np.ndarray,
    ep_bars: np.ndarray,
    ep_dirs: np.ndarray,
    ep_is_sign: np.ndarray,
    ep_mask: np.ndarray,
    ep_lrv_rloc: np.ndarray,
    ep_lrv_rvol: np.ndarray,
    ep_lrv_floc: np.ndarray,
    r_psi: np.ndarray,
    r_inf: np.ndarray,
    r_psv: np.ndarray,
    r_inv: np.ndarray,
    f_psi: np.ndarray,
    f_inf: np.ndarray,
    has_f: bool,
    l_struct: float,
) -> tuple[float, float, float]:
    best_loc = -1e18
    best_flow = -1e18
    best_vol = -1e18
    n_ep = ep_ptr.size - 1
    for e in range(n_ep):
        p0 = ep_ptr[e]
        p1 = ep_ptr[e + 1]
        mk = ep_mask[e]
        if ep_is_sign[e]:
            ss = 0.0
            ir = 0.0
            for idx in range(p0, p1):
                b = ep_bars[idx] + sh
                if b >= n:
                    b -= n
                ss += ep_dirs[idx] * r_psi[b]
                ir += r_inf[b]
            if ir > 0.0:
                pen = 0.5 * math.log2(1.0 + ir)
                den = 2.0 * ir * ep_lrv_rloc[e]
                if (mk & 32) != 0:
                    g = (ss * ss / den / LN2 - pen) if ss > 0.0 else 0.0
                    v = g - l_struct
                    if v > best_loc:
                        best_loc = v
                if (mk & 64) != 0:
                    g = (ss * ss / den / LN2 - pen) if ss < 0.0 else 0.0
                    v = g - l_struct
                    if v > best_loc:
                        best_loc = v
            continue
        sr = 0.0
        ir = 0.0
        sv = 0.0
        iv = 0.0
        sf = 0.0
        iff = 0.0
        need_r = (mk & 30) != 0
        need_v = (mk & 1) != 0
        need_f = has_f and ((mk & 24) != 0)
        for idx in range(p0, p1):
            b = ep_bars[idx] + sh
            if b >= n:
                b -= n
            if need_r:
                sr += r_psi[b]
                ir += r_inf[b]
            if need_v:
                sv += r_psv[b]
                iv += r_inv[b]
            if need_f:
                sf += f_psi[b]
                iff += f_inf[b]
        if need_v:
            g = (sv * sv / (2.0 * iv * ep_lrv_rvol[e]) / LN2 - 0.5 * math.log2(1.0 + iv)) if iv > 0.0 else 0.0
            v = g - l_struct
            if v > best_vol:
                best_vol = v
        if (mk & 6) != 0:
            pen_r = 0.5 * math.log2(1.0 + ir) if ir > 0.0 else 0.0
            den_r = 2.0 * ir * ep_lrv_rloc[e] if ir > 0.0 else 1.0
            if (mk & 2) != 0:
                g = (sr * sr / den_r / LN2 - pen_r) if (ir > 0.0 and sr > 0.0) else 0.0
                v = g - l_struct
                if v > best_loc:
                    best_loc = v
            if (mk & 4) != 0:
                g = (sr * sr / den_r / LN2 - pen_r) if (ir > 0.0 and sr < 0.0) else 0.0
                v = g - l_struct
                if v > best_loc:
                    best_loc = v
        if need_f:
            gr = (sr * sr / (2.0 * ir * ep_lrv_rloc[e]) / LN2 - 0.5 * math.log2(1.0 + ir)) if ir > 0.0 else 0.0
            pen_f = 0.5 * math.log2(1.0 + iff) if iff > 0.0 else 0.0
            den_f = 2.0 * iff * ep_lrv_floc[e] if iff > 0.0 else 1.0
            if (mk & 8) != 0:
                gf = (sf * sf / den_f / LN2 - pen_f) if (iff > 0.0 and sf > 0.0) else 0.0
                v = (gf + gr) - l_struct
                if v > best_flow:
                    best_flow = v
            if (mk & 16) != 0:
                gf = (sf * sf / den_f / LN2 - pen_f) if (iff > 0.0 and sf < 0.0) else 0.0
                v = (gf + gr) - l_struct
                if v > best_flow:
                    best_flow = v
    return best_loc, best_flow, best_vol


# ---------------------------------------------------------------------------
# Clock grammar, menus & zero-global hierarchical schedule prior
# ---------------------------------------------------------------------------
W_POST = (1, 3, 6)
W_PRE = (1, 3, 6, 12)
CLOCK_MASKS = ("all", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI")
_WD = ("Mon", "Tue", "Wed", "Thu", "Fri")
HIER_TYPES = ("DAILY", "LOCAL", "WEEKDAY", "WKSUBSET")
SCHED_ZONE_UTC_OFFSET = {"TKY": 9 * 60}
_DAY_OK = {
    "all": None,
    "Wkday": {"Mon", "Tue", "Wed", "Thu", "Fri", "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI"},
    "Wed": {"Wed", "MonThu", "TueThu", "Wkday"},
    "Fri": {"Fri", "MonFri", "Wkday"},
    "GOTOBI": {"GOTOBI"},
}
N_GRAMMAR = (288 + sum(k * 12 for k in (1, 2, 4, 8, 12, 24)) + 2 * 5 * 288 + 5 * 288) * 37 * 21 + 36 * 21
L_STRUCT_CLOCK = 1.0 + math.log2(N_GRAMMAR)

DEFAULT_HIER_CORPUS = {
    "doc": {"DAILY": [6, 6], "WEEKDAY": [1, 4], "WKSUBSET": [5, 2]},
    "n_ref": 2304,
    "target": {"f": 7, "r": 17},
    "type": {"DAILY": 12, "WEEKDAY": 5, "WKSUBSET": 7},
}


def clock_type(name: str) -> str:
    if name.startswith("DAILY_"):
        return "DAILY"
    if "@" in name:
        return "WEEKDAY" if name.split("@", 1)[0] in CLOCK_MASKS[1:8] else "WKSUBSET"
    return "LOCAL"


def mask_days_set(name: str | None) -> set[str] | None:
    if name in ("all", None):
        return None
    fixed = {
        "MonThu": {"Mon", "Tue", "Wed", "Thu"},
        "TueThu": {"Tue", "Wed", "Thu"},
        "Wkday": set(_WD),
        "GOTOBI": set(),
        "ME": set(),
        "MS": set(),
        "D15": set(),
    }
    if name in fixed:
        return fixed[name]
    base = name.split("|")[0]
    return {base[i : i + 3] for i in range(0, len(base), 3)}


def _gotobi(ts: pd.DatetimeIndex) -> np.ndarray:
    days = pd.DatetimeIndex(ts.normalize().unique())
    target = set()
    for d in days:
        last = (d + pd.offsets.MonthEnd(0)).day
        if d.day in (5, 10, 15, 20, 25) or d.day == last:
            t = d
            while t.day_of_week >= 5:
                t -= pd.Timedelta(days=1)
            target.add(t)
    return np.asarray(ts.normalize().isin(list(target)), dtype=bool)


def daily_clocks(s: MarketStream, min_share: float = 0.5) -> list[tuple[str, np.ndarray]]:
    sc = ~s.presample
    days = np.unique(s.local_date[sc & s.valid]).size
    if days == 0:
        return []
    tod_u = s.tod_UTC
    out: list[tuple[str, np.ndarray]] = []
    for b in range(DAY):
        m = (tod_u == b) & s.valid & sc
        if np.unique(s.local_date[m]).size >= min_share * days:
            out.append((f"DAILY_{b // 12:02d}:{(b % 12) * 5:02d}", tod_u == b))
    seen = {np.flatnonzero(mk & sc).tobytes() for _, mk in out}
    for z in ("NY", "LON"):
        tz = getattr(s, f"tod_{z}")
        for b in range(DAY):
            mk = tz == b
            m = mk & s.valid & sc
            key = np.flatnonzero(mk & sc).tobytes()
            if key in seen or np.unique(s.local_date[m]).size < min_share * days:
                continue
            seen.add(key)
            out.append((f"{z}_{b // 12:02d}:{(b % 12) * 5:02d}", mk))
    return out


def cond_clocks(s: MarketStream, daily: list[tuple[str, np.ndarray]], conds: tuple[str, ...]) -> list[tuple[str, np.ndarray]]:
    ts = pd.DatetimeIndex(s.ts)
    dow = np.asarray(ts.day_of_week, dtype=np.int64)
    dom = np.asarray(ts.day, dtype=np.int64)
    me = np.asarray(ts.is_month_end) | np.asarray((ts + pd.Timedelta(days=1)).day == 1)
    masks: dict[str, np.ndarray] = {c: dow == i for i, c in enumerate(CLOCK_MASKS[1:8])}
    masks.update({
        "MS": dom == 1,
        "D15": dom == 15,
        "ME": me,
        "MonThu": dow <= 3,
        "TueThu": (dow >= 1) & (dow <= 3),
        "MonFri": (dow == 0) | (dow == 4),
        "Wkday": dow <= 4,
        "GOTOBI": _gotobi(ts),
    })
    for c in conds:
        if c in masks:
            continue
        if c.endswith("|ME"):
            masks[c] = masks[c[:3]] | me
        elif len(c) == 6 and c[:3] in _WD and c[3:] in _WD:
            masks[c] = masks[c[:3]] | masks[c[3:]]
    out = []
    for name, m in daily:
        if not name.startswith("DAILY_"):
            continue
        hhmm = name.split("_", 1)[1]
        mb = np.asarray(m, dtype=bool)
        for c in conds:
            if c in masks:
                out.append((f"{c}@{hhmm}", mb & masks[c]))
    return out


def clock_menu(s: MarketStream, cond_set: tuple[str, ...]) -> list[tuple[str, np.ndarray]]:
    daily = daily_clocks(s)
    return daily + cond_clocks(s, daily, tuple(cond_set))


def _load_schedules() -> list[tuple[str, int, str]]:
    p = pathlib.Path(__file__).resolve().parents[1] / "data" / "documented_schedules.json"
    ent = json.loads(p.read_text(encoding="utf-8"))["entries"]
    out = []
    for e in ent:
        h, m = e["time"].split(":")
        t = int(h) * 60 + int(m)
        z = e["zone"]
        if z in SCHED_ZONE_UTC_OFFSET:
            z, t = "UTC", (t - SCHED_ZONE_UTC_OFFSET[z]) % 1440
        out.append((z, t, e["days"]))
    return out


def _is_documented(name: str, sched: list[tuple[str, int, str]], tol: int = 10) -> bool:
    mask = None
    if "@" in name:
        mask, hhmm = name.split("@", 1)
        zone = "UTC"
    else:
        zone, hhmm = name.split("_", 1)
        zone = "UTC" if zone == "DAILY" else zone
    h, m = hhmm.split(":")
    t = int(h) * 60 + int(m)
    wd = {"Mon", "Tue", "Wed", "Thu", "Fri"}
    for z, te, days in sched:
        if z != zone:
            continue
        if min((t - te) % 1440, (te - t) % 1440) > tol:
            continue
        ok = _DAY_OK.get(days)
        if ok is None or mask is None or mask in ok:
            return True
        md = mask_days_set(mask) or set()
        if (days == "Wkday" and bool(md) and md <= wd) or (days in wd and days in md):
            return True
    return False


def hier_clock_prior_bits(clock_names: list[str], target: str = "r", corpus: dict | None = None) -> tuple[np.ndarray, dict]:
    corp = corpus or DEFAULT_HIER_CORPUS
    sched = _load_schedules()
    tc = corp.get("type", {})
    n = sum(tc.get(t, 0) for t in HIER_TYPES)
    p_type = {t: (tc.get(t, 0) + 0.5) / (n + len(HIER_TYPES) / 2.0) for t in HIER_TYPES}
    p_doc = {t: (corp.get("doc", {}).get(t, [0, 0])[0] + 0.5) / (sum(corp.get("doc", {}).get(t, [0, 0])) + 1.0) for t in HIER_TYPES}
    rc, fc = corp.get("target", {}).get("r", 0), corp.get("target", {}).get("f", 0)
    p_target = {"r": (rc + 0.5) / (rc + fc + 1.0), "f": (fc + 0.5) / (rc + fc + 1.0)}
    n_ref = float(corp.get("n_ref", 2304))

    typ = [clock_type(c) for c in clock_names]
    doc = [_is_documented(c, sched) for c in clock_names]
    cnt: dict[tuple[str, bool], int] = {}
    for t, d in zip(typ, doc):
        cnt[(t, d)] = cnt.get((t, d), 0) + 1
    L = np.array([
        -math.log2(p_type[t]) - math.log2(p_doc[t] if d else 1.0 - p_doc[t])
        + math.log2(cnt[(t, d)]) - math.log2(p_target[target])
        for t, d in zip(typ, doc)
    ], dtype=np.float64)
    adj = math.log2(n_ref) - L
    meta = {"target": target, "n_clocks": len(clock_names), "n_ref_bits": math.log2(n_ref)}
    return adj, meta


class DailyContext:
    """Zero-global context for daily/local/conditional clock scanning."""

    def __init__(
        self,
        s: MarketStream,
        base_r: dict,
        clocks: list[tuple[str, np.ndarray]],
        bars_per_day: int = DAY,
        w_pre: tuple[int, ...] = W_PRE,
        w_post: tuple[int, ...] = W_POST,
        rot: tuple[int, int] = (12, 12),
        min_day: int = 25,
        l_struct: float = L_STRUCT_CLOCK,
    ):
        self.bpd = int(bars_per_day)
        self.rot = rot
        self.min_day = int(min_day)
        self.kernels = ("PRICE+", "PRICE-") + tuple(f"REVERSAL{w}" for w in w_pre) + ("VOL",)
        self.l_struct = float(l_struct)
        blk0 = np.asarray(s.block, dtype=np.int64)
        non_pre = blk0[~s.presample]
        b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
        self.blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
        self.nblk = max(1, int(self.blk.max()) + 1)
        self.valid = np.asarray(s.valid, dtype=bool)
        self.n = self.blk.size
        self.z = np.asarray(base_r["z"], dtype=np.float64)
        self.nu = np.where(np.isfinite(base_r["nu"]), base_r["nu"], 5.0).astype(np.float64)
        self.mu = np.asarray(base_r["mu"], dtype=np.float64)
        self.sig = np.asarray(base_r["sig"], dtype=np.float64)
        self.scored = np.isfinite(self.z) & (self.blk >= 0)
        self.r = np.asarray(s.r, dtype=np.float64)
        self.names = [c[0] for c in clocks]
        lists = [np.flatnonzero(np.asarray(c[1], dtype=bool) & self.valid & self.scored) for c in clocks]
        self.tick_ptr = np.r_[0, np.cumsum([x.size for x in lists])].astype(np.int64)
        self.ticks = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, dtype=np.int64)
        self.wposts = np.array(w_post, dtype=np.int64)
        self.wpres = np.array(w_pre, dtype=np.int64)
        self.clock_idx = {nm: i for i, nm in enumerate(self.names)}
        # Precomputed fast vectorized clock-screen index maps (UTC weekday matrix + NY/LON + special masks)
        self.tod_u = np.asarray(s.tod_UTC, dtype=np.int64)
        self.tod_ny = np.asarray(s.tod_NY, dtype=np.int64)
        self.tod_lon = np.asarray(s.tod_LON, dtype=np.int64)
        self.dow_u = np.asarray(s.dow, dtype=np.int64)
        self.dow_tod = self.dow_u * self.bpd + self.tod_u
        self.v_idx = np.flatnonzero(self.valid)
        self.v_pos = np.full(self.n, -1, dtype=np.int64)
        self.v_pos[self.v_idx] = np.arange(self.v_idx.size, dtype=np.int64)
        self._init_fast_maps(s)
        self.dow_tod_v = np.ascontiguousarray(self.dow_tod[self.v_idx], dtype=np.int64)
        self.tod_ny_v = np.ascontiguousarray(self.tod_ny[self.v_idx], dtype=np.int64)
        self.tod_lon_v = np.ascontiguousarray(self.tod_lon[self.v_idx], dtype=np.int64)
        self.tod_u_v = np.ascontiguousarray(self.tod_u[self.v_idx], dtype=np.int64)
        self.sp_masks_v = (
            np.ascontiguousarray(np.stack([m[self.v_idx] for m in self._sp_masks]).astype(np.int8))
            if self._sp_masks
            else np.zeros((0, self.v_idx.size), dtype=np.int8)
        )

    def _init_fast_maps(self, s: MarketStream) -> None:
        wd_idx: dict[str, int] = {}
        wd_rows: list[np.ndarray] = []
        sp_idx: dict[str, int] = {}
        sp_names: list[str] = []
        day_names = CLOCK_MASKS[1:8]
        clk_kind = np.full(len(self.names), 4, dtype=np.int64)  # 0=wd,1=ny,2=lon,3=sp,4=other
        clk_row = np.zeros(len(self.names), dtype=np.int64)
        clk_col = np.zeros(len(self.names), dtype=np.int64)
        has_ny = False
        has_lon = False
        other_list = []

        def _parse_hhmm(hhmm: str) -> int | None:
            parts = hhmm.split(":")
            if len(parts) != 2:
                return None
            h, m = int(parts[0]), int(parts[1])
            if 0 <= h < 24 and 0 <= m < 60 and m % 5 == 0:
                return h * 12 + m // 5
            return None

        for ci, nm in enumerate(self.names):
            if nm.startswith("DAILY_"):
                b = _parse_hhmm(nm[6:])
                if b is not None:
                    if "all" not in wd_idx:
                        wd_idx["all"] = len(wd_rows)
                        wd_rows.append(np.ones(7, dtype=np.float64))
                    clk_kind[ci], clk_row[ci], clk_col[ci] = 0, wd_idx["all"], b
                    continue
            elif nm.startswith("NY_"):
                b = _parse_hhmm(nm[3:])
                if b is not None:
                    clk_kind[ci], clk_row[ci], clk_col[ci] = 1, 0, b
                    has_ny = True
                    continue
            elif nm.startswith("LON_"):
                b = _parse_hhmm(nm[4:])
                if b is not None:
                    clk_kind[ci], clk_row[ci], clk_col[ci] = 2, 0, b
                    has_lon = True
                    continue
            elif "@" in nm:
                msk, hhmm = nm.split("@", 1)
                b = _parse_hhmm(hhmm)
                if b is not None:
                    ds = mask_days_set(msk)
                    if ds is not None and len(ds) > 0:
                        if msk not in wd_idx:
                            row = np.array([1.0 if d in ds else 0.0 for d in day_names], dtype=np.float64)
                            wd_idx[msk] = len(wd_rows)
                            wd_rows.append(row)
                        clk_kind[ci], clk_row[ci], clk_col[ci] = 0, wd_idx[msk], b
                        continue
                    if msk not in sp_idx:
                        sp_idx[msk] = len(sp_names)
                        sp_names.append(msk)
                    clk_kind[ci], clk_row[ci], clk_col[ci] = 3, sp_idx[msk], b
                    continue
            other_list.append(ci)

        self._wd_mat = np.vstack(wd_rows) if wd_rows else np.zeros((0, 7), dtype=np.float64)
        self._has_wd = bool(wd_rows)
        self._has_ny = has_ny
        self._has_lon = has_lon
        self._sp_masks: list[np.ndarray] = []
        if sp_names:
            ts = pd.DatetimeIndex(s.ts)
            dow = np.asarray(ts.day_of_week, dtype=np.int64)
            dom = np.asarray(ts.day, dtype=np.int64)
            me = np.asarray(ts.is_month_end) | np.asarray((ts + pd.Timedelta(days=1)).day == 1)
            base_sp = {
                "GOTOBI": _gotobi(ts),
                "MS": dom == 1,
                "D15": dom == 15,
                "ME": me,
            }
            for i, dnm in enumerate(day_names):
                base_sp[dnm] = dow == i
            for msk in sp_names:
                if msk in base_sp:
                    self._sp_masks.append(base_sp[msk])
                elif msk.endswith("|ME") and msk[:3] in base_sp:
                    self._sp_masks.append(base_sp[msk[:3]] | me)
                else:
                    self._sp_masks.append(np.zeros(self.n, dtype=bool))
        self._clk_idx_wd = np.flatnonzero(clk_kind == 0)
        self._clk_row_wd, self._clk_col_wd = clk_row[self._clk_idx_wd], clk_col[self._clk_idx_wd]
        self._clk_idx_ny = np.flatnonzero(clk_kind == 1)
        self._clk_col_ny = clk_col[self._clk_idx_ny]
        self._clk_idx_lon = np.flatnonzero(clk_kind == 2)
        self._clk_col_lon = clk_col[self._clk_idx_lon]
        self._clk_idx_sp = np.flatnonzero(clk_kind == 3)
        self._clk_row_sp, self._clk_col_sp = clk_row[self._clk_idx_sp], clk_col[self._clk_idx_sp]
        self._other_clks = other_list

    def fast_clock_screen(
        self,
        z: np.ndarray | None = None,
        rraw: np.ndarray | None = None,
        bar_lo: int = 0,
        bar_hi: int | None = None,
        adj: np.ndarray | None = None,
    ) -> np.ndarray:
        """Single-pass Numba Student-t score-information screen over all clocks/kernels/w_posts (<15ms/draw)."""
        z_u = self.z if z is None else z
        r_u = self.r if rraw is None else rraw
        lo = int(bar_lo)
        hi = self.n if bar_hi is None else int(bar_hi)
        nc = len(self.names)
        nw = self.wposts.size
        nr = self.wpres.size
        nk = 3 + nr
        out = np.zeros((nc, nk, nw), dtype=np.float64)
        if nc == 0 or self.v_idx.size == 0 or lo >= hi:
            g = out.reshape(-1) - self.l_struct
            return g + adj if adj is not None else g

        p_lo = int(np.searchsorted(self.v_idx, lo))
        p_hi = int(np.searchsorted(self.v_idx, hi))
        if p_lo >= p_hi:
            g = out.reshape(-1) - self.l_struct
            return g + adj if adj is not None else g

        m7, mny, mlon, msp, cpsi, cinf, cpsv, cinv, cs_r, cn_r = _fast_clock_accum_njit(
            z_u, self.nu, r_u, self.blk, self.v_idx,
            self.dow_tod_v, self.tod_ny_v, self.tod_lon_v, self.tod_u_v,
            self.sp_masks_v, self._has_wd, self._has_ny, self._has_lon,
            self.bpd, self.wposts, self.wpres, p_lo, p_hi,
        )

        # Build fallback tick positions for non-standard override clock names (if any)
        other_pos = []
        for ci in self._other_clks:
            tk = self.ticks[self.tick_ptr[ci] : self.tick_ptr[ci + 1]]
            tk = tk[(tk >= lo) & (tk < hi)]
            other_pos.append((ci, self.v_pos[tk]))

        kc = 4 + 2 * nr
        agg = np.zeros((kc, nc), dtype=np.float64)
        n_wd = self._wd_mat.shape[0]
        mwd = np.empty((kc, n_wd, self.bpd), dtype=np.float64) if self._has_wd else None

        for wi in range(nw):
            w = int(self.wposts[wi])
            if self._has_wd:
                for kk in range(kc):
                    mwd[kk] = self._wd_mat @ m7[wi, kk].reshape(7, self.bpd)
                agg[:, self._clk_idx_wd] = mwd[:, self._clk_row_wd, self._clk_col_wd]
            if self._has_ny:
                agg[:, self._clk_idx_ny] = mny[wi][:, self._clk_col_ny]
            if self._has_lon:
                agg[:, self._clk_idx_lon] = mlon[wi][:, self._clk_col_lon]
            if self.sp_masks_v.shape[0] > 0:
                agg[:, self._clk_idx_sp] = msp[wi][:, self._clk_row_sp, self._clk_col_sp]

            S_loc, I_loc, S_vol, I_vol = agg[0], agg[1], agg[2], agg[3]
            if other_pos:
                for ci, op in other_pos:
                    if op.size:
                        oe = np.minimum(op + w, p_hi)
                        S_loc[ci] = float(np.sum(cpsi[oe] - cpsi[op]))
                        I_loc[ci] = float(np.sum(cinf[oe] - cinf[op]))
                        S_vol[ci] = float(np.sum(cpsv[oe] - cpsv[op]))
                        I_vol[ci] = float(np.sum(cinv[oe] - cinv[op]))

            g_loc = np.where(I_loc > 0.0, S_loc * S_loc / (2.0 * np.maximum(I_loc, 1e-12)) / LN2 - 0.5 * np.log2(1.0 + I_loc), 0.0)
            out[:, 0, wi] = np.where(S_loc > 0.0, g_loc, 0.0)
            out[:, 1, wi] = np.where(S_loc < 0.0, g_loc, 0.0)
            out[:, nk - 1, wi] = np.where(I_vol > 0.0, S_vol * S_vol / (2.0 * np.maximum(I_vol, 1e-12)) / LN2 - 0.5 * np.log2(1.0 + I_vol), 0.0)

            for ri in range(nr):
                S_rev, I_rev = agg[4 + 2 * ri], agg[5 + 2 * ri]
                if other_pos:
                    wpi = int(self.wpres[ri])
                    for ci, op in other_pos:
                        if op.size:
                            tk = self.v_idx[op]
                            okx = (tk >= wpi) & ((cn_r[tk] - cn_r[np.maximum(tk - wpi, 0)]) == wpi)
                            if np.any(okx):
                                rx = -(cs_r[tk[okx]] - cs_r[tk[okx] - wpi])
                                rms = float(np.sqrt(np.mean(rx * rx)))
                                if rms > 0.0:
                                    xvn = rx / rms
                                    opk = op[okx]
                                    oek = np.minimum(opk + w, p_hi)
                                    S_rev[ci] = float(np.sum(xvn * (cpsi[oek] - cpsi[opk])))
                                    I_rev[ci] = float(np.sum(xvn * xvn * (cinf[oek] - cinf[opk])))
                out[:, 2 + ri, wi] = np.where(
                    I_rev > 0.0,
                    S_rev * S_rev / (2.0 * np.maximum(I_rev, 1e-12)) / LN2 - 0.5 * np.log2(1.0 + I_rev),
                    0.0,
                )

        g = out.reshape(-1) - self.l_struct
        return g + adj if adj is not None else g

    def actors(self) -> list[tuple[str, str, int]]:
        return [(c, k, int(wp)) for c in self.names for k in self.kernels for wp in self.wposts]

    def search(
        self,
        z: np.ndarray | None = None,
        rraw: np.ndarray | None = None,
        bar_lo: int = 0,
        bar_hi: int | None = None,
        adj: np.ndarray | None = None,
    ) -> np.ndarray:
        z_u = self.z if z is None else z
        r_u = self.r if rraw is None else rraw
        hi = self.n if bar_hi is None else int(bar_hi)
        res = _family_clock_njit(
            self.ticks, self.tick_ptr, self.valid, z_u, self.nu, r_u,
            self.blk, self.nblk, self.wposts, self.wpres, int(bar_lo), hi,
        )
        g = res.transpose(0, 2, 1).reshape(-1) - self.l_struct
        return g + adj if adj is not None else g

    def actor_cols(self, actor: tuple[str, str, int]) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
        clock, kernel, wp = actor[0], actor[1], int(actor[2])
        i = self.clock_idx[clock]
        ticks = self.ticks[self.tick_ptr[i] : self.tick_ptr[i + 1]]
        bars, tk = _episode_bars_njit(ticks, self.valid, wp, self.n)
        if kernel.startswith("PRICE"):
            return [("loc", bars, np.ones(bars.size), 1 if kernel.endswith("+") else -1)]
        if kernel == "VOL":
            return [("scale", bars, np.ones(bars.size), 0)]
        wpre = int(kernel[len("REVERSAL"):])
        fin = np.isfinite(self.r)
        cs = np.r_[0.0, np.cumsum(np.where(fin, self.r, 0.0))]
        cn = np.r_[0, np.cumsum(fin.astype(np.int64))]
        x = np.array([_reversal_njit(cs, cn, int(t), wpre) for t in tk], dtype=np.float64)
        ok = np.isfinite(x)
        return [("loc", bars[ok], x[ok], 0)]

    def rotate(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(seed))
        u_rand = rng.random(max(1, self.n // self.bpd))
        z2 = _rotate_within_day_njit(self.z, self.scored, self.bpd, int(self.rot[0]), int(self.rot[1]), self.min_day, u_rand)
        r2 = np.where(self.scored, self.mu + self.sig * z2, self.r)
        return z2, r2


def _family_S(g: np.ndarray, acts: list[tuple[str, str, int]], kind: str) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    sel = np.array([(a[1] == "VOL") == (kind == "CLOCK-VOL") for a in acts], dtype=bool)
    clocks = sorted({a[0] for a in acts})
    cmap = {c: i for i, c in enumerate(clocks)}
    cid = np.array([cmap[a[0]] for a in acts], dtype=np.int64)
    S = np.full(max(1, len(clocks)), -np.inf, dtype=np.float64)
    if sel.size and np.any(sel):
        np.maximum.at(S, cid[sel], g[sel])
    return S, clocks, sel, cid


def run_clock_families(
    s: MarketStream,
    base_r: dict,
    cfg: EngineConfig,
    target: str = "r",
    fam_names: tuple[str, ...] = ("CLOCK-LOC", "CLOCK-VOL"),
    n_fam: int | None = None,
    seed_rot: int = 89_000_000,
    tail_gpd: dict | None = None,
    use_hier_prior: bool = True,
) -> tuple[dict[str, dict], dict]:
    """Run CLOCK-LOC / CLOCK-VOL (or CLOCK-FLOC when target='f') with zero globals."""
    clocks = clock_menu(s, cfg.cond_set)
    s_use = s if target == "r" else MarketStream(**{**s.__dict__, "r": np.asarray(s.f, dtype=np.float64)})
    ctx = DailyContext(s_use, base_r, clocks)
    acts = ctx.actors()
    if not acts:
        return {k: {"accepted": [], "steps": [], "note": "no clocks"} for k in fam_names}, {}

    adj = None
    sched_meta = {}
    if use_hier_prior:
        cb, sched_meta = hier_clock_prior_bits(ctx.names, target=target)
        adj = np.array([cb[ctx.clock_idx[a[0]]] for a in acts], dtype=np.float64)

    def _exact_actor(zc: np.ndarray, act: tuple[str, str, int], idx_i: int) -> float:
        cols = ctx.actor_cols(act)
        loc = [(c[1], c[2]) for c in cols if c[0] == "loc"]
        sc = [(c[1], c[2]) for c in cols if c[0] == "scale"]
        lsg = [c[3] for c in cols if c[0] == "loc"] or None
        fr = fitting.fit(zc, ctx.nu, ctx.blk, loc_cols=loc, scale_cols=sc, loc_signs=lsg, prior_n0=cfg.prior_n0, min_past=cfg.fit_min_past)
        return float(fr.total - ctx.l_struct + (adj[idx_i] if adj is not None else 0.0))

    nf = int(n_fam or len(cfg.families))
    a_f = float(cfg.alpha) / max(1, nf)
    g_obs = ctx.fast_clock_screen(adj=adj)
    # EXACT-FIRST per family: skip null draws completely if screen winner <= 0 or exact MAP <= 0
    obs: dict[str, float] = {}
    first_exact: dict[str, tuple[int, int, float, float]] = {}
    for k in fam_names:
        S, cl, sel, cid = _family_S(g_obs, acts, k)
        ci = int(np.argmax(S))
        i = int(np.argmax(np.where(sel & (cid == ci), g_obs, -np.inf)))
        s_val = float(S[ci])
        if s_val > 0.0:
            ex_val = _exact_actor(ctx.z, acts[i], i)
        else:
            ex_val = -1e9
        first_exact[k] = (ci, i, s_val, ex_val)
        obs[k] = s_val if (s_val > 0.0 and ex_val > 0.0) else -1e9

    def _draw(j: int) -> dict[str, float]:
        z2, r2 = ctx.rotate(seed_rot + j)
        g = ctx.fast_clock_screen(z2, r2, adj=adj)
        return {k: float(_family_S(g, acts, k)[0].max()) for k in fam_names}

    tg = tail_gpd if tail_gpd is not None else {"frac": 0.1, "n0": 300}
    vals, taus, ks, drawn, nplan, dec = nulls.run_sequential(
        obs, _draw, a_f, tail_gpd=tg, need_positive=True,
    )

    out: dict[str, dict] = {}
    for k in fam_names:
        nm = vals[k]
        tau = taus[k]
        zc, rc = ctx.z.copy(), ctx.r.copy()
        removed: set[str] = set()
        steps = []
        for step_idx in range(int(cfg.max_steps)):
            if step_idx == 0:
                ci, i, s_val, ex_val = first_exact[k]
                cl = sorted({a[0] for a in acts})
            else:
                g = ctx.fast_clock_screen(zc, rc, adj=adj)
                S, cl, sel, cid = _family_S(g, acts, k)
                for c_rem in removed:
                    S[cl.index(c_rem)] = -np.inf
                ci = int(np.argmax(S))
                i = int(np.argmax(np.where(sel & (cid == ci), g, -np.inf)))
                s_val = float(S[ci])
                ex_val = _exact_actor(zc, acts[i], i) if (s_val > tau and s_val > 0.0) else -1e9
            ok = bool(s_val > tau and s_val > 0.0 and ex_val > 0.0)
            p_emp = float((1.0 + np.sum(nm >= s_val)) / (1.0 + nm.size)) if nm.size else 1.0
            rec = {
                "clock": cl[ci],
                "actor": list(acts[i]),
                "S": float(s_val),
                "G_exact": float(ex_val) if math.isfinite(ex_val) and ex_val > -1e8 else None,
                "accepted": ok,
                "p_first_step_null": dec[k].get("p_tail") if dec[k].get("p_tail") is not None else p_emp,
                "p": dec[k].get("p_tail") if dec[k].get("p_tail") is not None else p_emp,
            }
            steps.append(rec)
            if not ok:
                break
            cols = ctx.actor_cols(acts[i])
            loc = [(c[1], c[2]) for c in cols if c[0] == "loc"]
            sc = [(c[1], c[2]) for c in cols if c[0] == "scale"]
            lsg = [c[3] for c in cols if c[0] == "loc"] or None
            fr = fitting.fit(zc, ctx.nu, ctx.blk, loc_cols=loc, scale_cols=sc, loc_signs=lsg, prior_n0=cfg.prior_n0, min_past=cfg.fit_min_past)
            zc = fitting.adjusted_z(zc, fr)
            rc = np.where(ctx.scored, ctx.mu + ctx.sig * zc, ctx.r)
            removed.add(cl[ci])
        out[k] = {
            "alpha_family": a_f,
            "tau": float(tau),
            "n_null": int(nm.size),
            "decision": dec[k],
            "steps": steps,
            "accepted": [x for x in steps if x["accepted"]],
        }
    return out, sched_meta


# ---------------------------------------------------------------------------
# CLOCK-SIGNED
# ---------------------------------------------------------------------------
CS_SOURCES = ("FLOW", "RET")
CS_KS = (1, 2, 3, -72, -144, -288)
CS_KPOS = (1, 2, 3)
CS_WS = (4, 6, 12, 24, 36)
CS_DECAYS = ("flat", "exp")
CS_DAYMASKS = (
    ("all", "Mon-Fri", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    + tuple(a + b for i, a in enumerate(_WD) for b in _WD[i + 1 :])
)


def _cs_mask_days(mask: str) -> np.ndarray:
    if mask == "all":
        return np.ones(7, dtype=bool)
    if mask == "Mon-Fri":
        return np.arange(7) < 5
    names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    if mask in names:
        return np.arange(7) == names.index(mask)
    return np.isin(np.arange(7), [names.index(mask[i : i + 3]) for i in range(0, len(mask), 3)])


def _cs_open_sign(x: np.ndarray, k: int) -> np.ndarray:
    n = x.size
    c = np.r_[0.0, np.cumsum(x)]
    if k < 0:
        kk = -k
        out = np.zeros(n, dtype=np.float64)
        if kk < n:
            t = np.arange(kk, n)
            out[kk:] = np.sign(c[t] - c[t - kk])
        return out
    hi = np.minimum(np.arange(n) + k, n)
    return np.sign(c[hi] - c[np.arange(n)])


def _cs_rival_cols(s: MarketStream, idx: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    cols = []
    for src in CS_SOURCES:
        x = np.where(np.isfinite(s.f if src == "FLOW" else s.r), (s.f if src == "FLOW" else s.r), 0.0)
        for k in CS_KPOS:
            ps = _cs_open_sign(x, -k)
            cols.append((idx, ps[idx]))
        p1 = _cs_open_sign(x, -1)
        c = np.r_[0.0, np.cumsum(p1)]
        n = p1.size
        for w in (12, 36):
            lo = np.maximum(np.arange(n) + 1 - w, 0)
            ma = (c[np.arange(n) + 1] - c[lo]) / float(w)
            cols.append((idx, ma[idx]))
    dt = np.where(s.dow[idx] < 5, 0, s.dow[idx] - 4)
    return [(i, v * (dt == g)) for (i, v) in cols for g in range(3) if np.any(dt == g)]


def _cs_decay(dec: str, m: int) -> np.ndarray:
    return np.ones(m, dtype=np.float64) if dec == "flat" else np.exp(-np.arange(m, dtype=np.float64) / 12.0)


def _cs_wsum(a: np.ndarray, k: int, w: int, dw: np.ndarray) -> np.ndarray:
    n = a.size
    pad = np.r_[a, np.zeros(w, dtype=np.float64)]
    out = np.zeros(n, dtype=np.float64)
    for j in range(w - k):
        out += dw[j] * pad[k + j : k + j + n]
    return out


def _cs_program_cols(prog: dict, s: MarketStream, n: int) -> tuple[np.ndarray, np.ndarray]:
    src_arr = s.f if prog["source"] == "FLOW" else s.r
    x = _cs_open_sign(np.where(np.isfinite(src_arr), src_arr, 0.0), int(prog["k"]))
    koff, w = max(int(prog["k"]), 0), int(prog["w"])
    dw = _cs_decay(str(prog["decay"]), w - koff)
    tod = s.with_zone(str(prog.get("zone", "UTC"))).tod
    slots = tod == int(prog["slot_bar"])
    if prog.get("days", "all") != "all":
        slots &= _cs_mask_days(str(prog["days"]))[s.dow]
    bars, vals = [], []
    for q in np.flatnonzero(slots):
        if x[q] == 0.0:
            continue
        for j in range(w - koff):
            b = int(q) + koff + j
            if b < n:
                bars.append(b)
                vals.append(x[q] * dw[j])
    return np.asarray(bars, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def clocksigned_heldout_gains(s: MarketStream, grids: dict, prog: dict, n: int, prior_n0: float = 30.0) -> np.ndarray:
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    tgt = str(prog.get("target", "r"))
    z = np.asarray(grids[tgt]["z"], dtype=np.float64)
    nu = np.where(np.isfinite(grids[tgt]["nu"]), grids[tgt]["nu"], 5.0)
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = _cs_rival_cols(s, idx)
    bars, vals = _cs_program_cols(prog, s, n)
    base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc), prior_n0=prior_n0).bar_gains(n)
    full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals)], loc_signs=[0] * (len(rc) + 1), prior_n0=prior_n0).bar_gains(n)
    return full - base


def run_clock_signed(
    s: MarketStream,
    zr: np.ndarray,
    nur: np.ndarray,
    zf: np.ndarray,
    nuf: np.ndarray,
    blk: np.ndarray,
    valid: np.ndarray,
    cfg: EngineConfig,
    n_fam: int | None = None,
    seed: int = 89_800_000,
) -> dict:
    """Zero-global CLOCK-SIGNED scanner (r and f targets, within-day rotation null)."""
    targets = ("r", "f") if s.has_flow else ("r",)
    zones = tuple(cfg.cs_zones)
    l_struct = 1.0 + math.log2(DAY * len(CS_SOURCES) * len(CS_KS) * len(CS_WS) * len(CS_DECAYS)) + math.log2(len(CS_DAYMASKS)) + (1.0 if len(targets) > 1 else 0.0)
    nf = int(n_fam or len(cfg.families))
    a_f = (float(cfg.alpha) / max(1, nf)) / len(targets)
    md = np.stack([_cs_mask_days(m) for m in CS_DAYMASKS]).astype(np.float64)
    day_arr = s.day_index - int(s.day_index.min())
    uniq_days = np.unique(day_arr)
    ok_slot = np.asarray(valid, dtype=bool) & (blk >= 0)
    signs = {
        (src, k): _cs_open_sign(np.where(np.isfinite(s.f if src == "FLOW" else s.r), (s.f if src == "FLOW" else s.r), 0.0), k)
        for src in (CS_SOURCES if s.has_flow else ("RET",))
        for k in CS_KS
    }
    overall_best = None
    best_score = -np.inf
    overall_acc = False
    for tgt in targets:
        z = np.asarray(zf if tgt == "f" else zr, dtype=np.float64)
        nu = np.where(np.isfinite(nuf if tgt == "f" else nur), nuf if tgt == "f" else nur, 5.0)
        idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
        if idx.size < 200:
            continue
        rc = _cs_rival_cols(s, idx)
        z_res = fitting.adjusted_z(z, fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc), prior_n0=cfg.prior_n0))
        A = fitting.screen_arrays(z_res, nu)
        for zone in zones:
            tod = s.with_zone(zone).tod
            key0 = (s.dow * DAY + tod)[ok_slot]
            parts = {}
            for k in CS_KS:
                koff = max(k, 0)
                for w in CS_WS:
                    for dec in CS_DECAYS:
                        dw = _cs_decay(dec, w - koff)
                        ps = _cs_wsum(A["psi"] * A["ok"], koff, w, dw)[ok_slot]
                        inf = _cs_wsum(A["inf"] * A["ok"], koff, w, dw ** 2)[ok_slot]
                        im7 = np.bincount(key0, inf, 7 * DAY).reshape(7, DAY)
                        parts[(k, w, dec)] = (ps, md @ im7, inf)

            def _best_for_rot(rot_bar: np.ndarray | None) -> tuple[float, dict | None]:
                key = key0 if rot_bar is None else (s.dow[ok_slot] * DAY + (tod[ok_slot] + rot_bar) % DAY)
                top = (-np.inf, None)
                for (src, k), xs_full in signs.items():
                    xs = xs_full[ok_slot]
                    for w in CS_WS:
                        for dec in CS_DECAYS:
                            ps, im, inf = parts[(k, w, dec)]
                            if rot_bar is not None:
                                im = md @ np.bincount(key, inf, 7 * DAY).reshape(7, DAY)
                            sm7 = np.bincount(key, xs * ps, 7 * DAY).reshape(7, DAY)
                            sm = md @ sm7
                            g = np.where(im > 0.0, sm * sm / (2.0 * np.maximum(im, 1e-12)) / LN2 - 0.5 * np.log2(1.0 + im), 0.0) - l_struct
                            mi, j = np.unravel_index(int(np.argmax(g)), g.shape)
                            if g[mi, j] > top[0]:
                                top = (float(g[mi, j]), {
                                    "slot_bar": int(j), "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}",
                                    "kernel": "PRICE", "source": src, "k": int(k), "w": int(w),
                                    "decay": dec, "days": CS_DAYMASKS[mi], "zone": zone, "target": tgt,
                                })
                return top

            val, prog = _best_for_rot(None)
            if prog is None or val <= 0.0:
                continue
            bars, vals_c = _cs_program_cols(prog, s, z.size)
            base_fit = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc), prior_n0=cfg.prior_n0).total
            full_fit = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals_c)], loc_signs=[0] * (len(rc) + 1), prior_n0=cfg.prior_n0).total
            g_ex = full_fit - base_fit - l_struct
            if g_ex <= 0.0:
                continue
            rng = np.random.default_rng(seed + zlib.crc32(f"{tgt}/{zone}".encode()) % 10000)

            turn = nulls.InOrder(lambda rng=rng: rng.integers(12, DAY - 12, size=uniq_days.size))

            def _draw(j: int) -> dict[str, float]:
                offs = turn(j)
                rot_bar = offs[day_arr[ok_slot]]
                return {"CS": _best_for_rot(rot_bar)[0]}

            vals_n, taus, ks, _, nplan, dec = nulls.run_sequential(
                {"CS": val}, _draw, a_f / len(zones), tail_gpd={"frac": 0.1, "n0": 200}, need_positive=True,
            )
            acc = bool(val > taus["CS"] and g_ex > 0.0)
            if acc and g_ex > best_score:
                best_score = g_ex
                overall_best = prog
                overall_acc = True
    return {
        "alpha_family": a_f,
        "l_struct": l_struct,
        "best": overall_best,
        "G_exact": float(best_score) if overall_acc else None,
        "G_screen": float(best_score) if overall_acc else None,
        "accepted": overall_acc,
    }


# ---------------------------------------------------------------------------
# CLOCK-RET
# ---------------------------------------------------------------------------
CR_TS = (72, 288)
CR_RIVAL_TS = (12, 72, 288)
CR_MODES = (("in", 1), ("in", 2), ("in", 6), ("after", 6), ("after", 24))


def _cr_trailing_sign(r: np.ndarray, T: int) -> np.ndarray:
    r0 = np.where(np.isfinite(r), r, 0.0)
    c = np.r_[0.0, np.cumsum(r0)]
    out = np.zeros(r0.size, dtype=np.float64)
    if T < r0.size:
        t = np.arange(T, r0.size)
        out[T:] = np.sign(c[t] - c[t - T])
    return out


def _cr_trailing_value(r: np.ndarray, T: int) -> np.ndarray:
    r0 = np.where(np.isfinite(r), r, 0.0)
    c = np.r_[0.0, np.cumsum(r0)]
    out = np.zeros(r0.size, dtype=np.float64)
    if T < r0.size:
        t = np.arange(T, r0.size)
        out[T:] = c[t] - c[t - T]
        sd = float(np.std(out[T:])) + 1e-12
        out = out / sd
    return out


def _cr_rival_cols(s: MarketStream, idx: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    cols = []
    for T in CR_RIVAL_TS:
        cols.append((idx, _cr_trailing_sign(s.r, T)[idx]))
        cols.append((idx, _cr_trailing_value(s.r, T)[idx]))
    return cols


def _cr_program_cols(prog: dict, sgn: dict[int, np.ndarray], tod: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    x = sgn[int(prog["T"])]
    p = np.flatnonzero(tod == int(prog["slot_bar"]))
    shift = 0 if prog["mode"] == "in" else 1
    bars, vals = [], []
    for q in p:
        for k in range(int(prog["w"])):
            b = int(q) + shift + k
            if b < n and x[q] != 0.0:
                bars.append(b)
                vals.append(x[q])
    return np.asarray(bars, dtype=np.int64), np.asarray(vals, dtype=np.float64)


def _cr_win_sums(a: np.ndarray, w: int, shift: int) -> np.ndarray:
    n = a.size
    c = np.r_[0.0, np.cumsum(a)]
    lo = np.clip(np.arange(n) + shift, 0, n)
    hi = np.clip(np.arange(n) + shift + w, 0, n)
    return c[hi] - c[lo]


def run_clock_ret(
    s: MarketStream,
    zr: np.ndarray,
    nur: np.ndarray,
    zf: np.ndarray,
    nuf: np.ndarray,
    blk: np.ndarray,
    valid: np.ndarray,
    cfg: EngineConfig,
    n_fam: int | None = None,
    seed: int = 89_700_011,
) -> dict:
    nur = np.where(np.isfinite(nur), nur, 5.0)
    nuf = np.where(np.isfinite(nuf), nuf, 5.0)
    zones = tuple(cfg.cs_zones)
    tod_z: dict[str, np.ndarray] = {}
    for zn in zones:
        tz = np.asarray(s.with_zone(zn).tod, dtype=np.int64)
        if not any(np.array_equal(tz, prev) for prev in tod_z.values()):
            tod_z[zn] = tz
    if not tod_z:
        tod_z["UTC"] = np.asarray(s.tod_UTC, dtype=np.int64)
    sgn = {T: _cr_trailing_sign(s.r, T) for T in CR_TS}
    kernels = ("FLOW", "PRICE") if s.has_flow else ("PRICE",)

    idx_r = np.flatnonzero(np.isfinite(zr) & (blk >= 0))
    rc_r = _cr_rival_cols(s, idx_r)
    fr_r = fitting.fit(zr, nur, blk, loc_cols=rc_r, loc_signs=[0] * len(rc_r), prior_n0=cfg.prior_n0)
    zr_res = fitting.adjusted_z(zr, fr_r)
    Ar = fitting.screen_arrays(zr_res, nur)
    if s.has_flow:
        idx_f = np.flatnonzero(np.isfinite(zf) & (blk >= 0))
        rc_f = _cr_rival_cols(s, idx_f)
        fr_f = fitting.fit(zf, nuf, blk, loc_cols=rc_f, loc_signs=[0] * len(rc_f), prior_n0=cfg.prior_n0)
        zf_res = fitting.adjusted_z(zf, fr_f)
        Af = fitting.screen_arrays(zf_res, nuf)
    else:
        rc_f, fr_f = [], None
        Af = Ar

    ok_slot = np.asarray(valid, dtype=bool) & (blk >= 0) & (np.arange(s.ts.size) >= max(CR_TS))
    tod_ok_z = {zn: tz[ok_slot] for zn, tz in tod_z.items()}
    sgn_ok = {T: x[ok_slot] for T, x in sgn.items()}
    l_struct = 1.0 + math.log2(len(tod_z) * DAY * len(CR_TS) * len(kernels) * len(CR_MODES))

    # Precompute static window sums & denominator bins once: they do not depend on the zone
    ps_ok: dict[tuple[str, str, int], np.ndarray] = {}
    im_bin: dict[tuple[str, str, str, int], np.ndarray] = {}
    pen_bin: dict[tuple[str, str, str, int], np.ndarray] = {}
    for ker in kernels:
        A = Af if ker == "FLOW" else Ar
        psi_ok = A["psi"] * A["ok"]
        inf_ok = A["inf"] * A["ok"]
        for mode, w in CR_MODES:
            shift = 0 if mode == "in" else 1
            ps_ok[(ker, mode, w)] = _cr_win_sums(psi_ok, w, shift)[ok_slot]
            inf_ok_w = _cr_win_sums(inf_ok, w, shift)[ok_slot]
            for zn, tk in tod_ok_z.items():
                im_b = np.bincount(tk, inf_ok_w, DAY)
                im_bin[(zn, ker, mode, w)] = im_b
                pen_bin[(zn, ker, mode, w)] = 0.5 * np.log2(1.0 + im_b) + l_struct

    def _best(shift_days: int = 0) -> tuple[float, dict | None]:
        top = (-np.inf, None)
        for T, x in sgn.items():
            xs_ok = np.roll(x, shift_days * DAY)[ok_slot] if shift_days else sgn_ok[T]
            for ker in kernels:
                for mode, w in CR_MODES:
                    wp = xs_ok * ps_ok[(ker, mode, w)]
                    for zn, tk in tod_ok_z.items():
                        key = (zn, ker, mode, w)
                        sm = np.bincount(tk, wp, DAY)
                        im = im_bin[key]
                        g = np.where(im > 0.0, sm * sm / (2.0 * np.maximum(im, 1e-12)) / LN2 - pen_bin[key], -l_struct)
                        j = int(np.argmax(g))
                        if g[j] > top[0]:
                            top = (float(g[j]), {"slot_bar": j, "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}", "zone": zn, "T": T, "kernel": ker, "mode": mode, "w": w})
        return top

    val, prog = _best(0)
    ex, way = None, 1.0
    if prog is not None:
        if prog["kernel"] == "FLOW":
            z, nu, rc, base = zf, nuf, rc_f, float(fr_f.total)
        else:
            z, nu, rc, base = zr, nur, rc_r, float(fr_r.total)
        bars, vals_c = _cr_program_cols(prog, sgn, tod_z[prog["zone"]], z.size)
        full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars, vals_c)], loc_signs=[0] * (len(rc) + 1), prior_n0=cfg.prior_n0)
        ex = float(full.total - base - l_struct)
        way = -1.0 if full.coef[-1, -1] < 0 else 1.0                          # with the earlier move, or against it

    nf = int(n_fam or len(cfg.families))
    a_f = float(cfg.alpha) / max(1, nf)
    rng = np.random.default_rng(seed)
    obs = val if (ex is not None and ex > 0.0) else -1e9
    shift = nulls.InOrder(lambda: int(rng.integers(7, 61)))
    vals_n, taus, ks, _, nplan, dec = nulls.run_sequential(
        {"C": obs},
        lambda j: {"C": _best(shift(j))[0]},
        a_f, tail_gpd={"frac": 0.1, "n0": 250}, need_positive=True,
    )
    acc = bool(prog is not None and val > taus["C"] and val > 0.0 and ex is not None and ex > 0.0)
    p_use = dec["C"]["p_tail"] if dec["C"].get("p_tail") is not None else nulls.p_value(ks["C"], nplan)
    return {
        "alpha_family": a_f, "tau": float(taus["C"]), "n_null": int(vals_n["C"].size),
        "n_planned": nplan, "k": ks["C"], "p": float(p_use) if acc else None,
        "decision": dec["C"],
        "l_struct": l_struct, "best": prog, "G_screen": float(val), "G_exact": ex, "accepted": acc, "sign": way,
    }


def clockret_confirm(
    s: MarketStream,
    grids: dict,
    prog: dict,
    conf: np.ndarray,
    n_null: int,
    seed: int,
    seq_a: float | None = None,
    prior_n0: float = 30.0,
) -> tuple[float, float, str]:
    """Confirm CLOCK-RET using fast residualized shift null + GPD tail (safe non-day-multiple shifts)."""
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    nblk = max(1, int(blk.max()) + 1)
    tod = np.asarray(s.with_zone(str(prog.get("zone", "UTC"))).tod, dtype=np.int64)
    sgn = {T: _cr_trailing_sign(s.r, T) for T in CR_TS}
    fac = "f" if prog["kernel"] == "FLOW" else "r"
    z = np.asarray(grids[fac]["z"], dtype=np.float64)
    nu = np.where(np.isfinite(grids[fac]["nu"]), grids[fac]["nu"], 5.0)
    n = z.size
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = _cr_rival_cols(s, idx)
    bars, vals = _cr_program_cols(prog, sgn, tod, n)
    fr_base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc), prior_n0=prior_n0)
    base = fr_base.bar_gains(n)
    o = np.argsort(bars)
    full = fitting.fit(z, nu, blk, loc_cols=rc + [(bars[o], vals[o])], loc_signs=[0] * (len(rc) + 1), prior_n0=prior_n0).bar_gains(n)
    G = float((full - base)[conf].sum())
    if n_null <= 0 or not (G > 0.0):
        return G, 1.0, fac

    z_res = fitting.adjusted_z(z, fr_base)
    z_ok = np.isfinite(z_res) & (blk >= 0)
    val_ok = np.isfinite(vals) & (vals != 0.0)
    signs_arr = np.zeros(1, dtype=np.int64)

    def _res_gain_sum(b_arr: np.ndarray) -> float:
        m = z_ok[b_arr] & val_ok
        if not np.any(m):
            return 0.0
        bm = b_arr[m]
        vm = vals[m]
        ob = np.argsort(bm, kind="mergesort")
        bm_s = bm[ob]
        if bm_s.size > 1 and np.any(bm_s[1:] == bm_s[:-1]):
            return float(fitting.fit(z_res, nu, blk, loc_cols=[(bm_s, vm[ob])], loc_signs=[0], prior_n0=prior_n0).bar_gains(n)[conf].sum())
        nub = nu[bm_s]
        if prior_n0 > 0.0:
            vmed = float(np.median(nub))
            prec = np.array([max(prior_n0 * (vmed + 1.0) / (vmed + 3.0), 1.0)], dtype=np.float64)
        else:
            prec = np.ones(1, dtype=np.float64)
        _, gains, _ = fitting._prequential(
            z_res[bm_s], nub, blk[bm_s], vm[ob][:, None].copy(), 1, signs_arr, nblk, prec,
        )
        return float(gains[conf[bm_s]].sum())

    G_res = _res_gain_sum(bars)
    if not (G_res > 0.0):
        return G, 1.0, fac
    rng = np.random.default_rng(seed)
    use_gpd = n_null > 250
    shifts = nulls.sample_non_day_shifts(rng, n, day_bars=DAY, guard_bars=12, count=n_null)
    alpha_use = float(seq_a) if seq_a is not None else (4.0 / max(1, n_null))
    vals_n, taus, ks, _, _, dec = nulls.run_sequential(
        {"C": G_res},
        lambda j: {"C": _res_gain_sum((bars + int(shifts[j])) % n)},
        alpha_use,
        n=n_null,
        tail_gpd={"frac": 0.1, "n0": 250} if use_gpd else None,
        need_positive=True,
    )
    if G_res > taus["C"]:
        p_tail = dec["C"].get("p_tail")
        p_ret = float(p_tail) if p_tail is not None else float((1.0 + ks["C"]) / (1.0 + max(1, vals_n["C"].size)))
    else:
        p_ret = 1.0
    return G, p_ret, fac


# ---------------------------------------------------------------------------
# PERIODIC
# ---------------------------------------------------------------------------
PERIODS = sorted(
    d for d in (set(range(12, 73)) | set(range(75, 577, 3)))
    if DAY % d != 0 and DAY // math.gcd(DAY, d) > 12        # a cycle that meets only 12 times of day or fewer copies the daily volatility pattern
)
W_POST_P = (1, 3, 6)
K_PROP = 40


def run_periodic(
    zr: np.ndarray,
    nur: np.ndarray,
    zf: np.ndarray,
    nuf: np.ndarray,
    blk: np.ndarray,
    valid: np.ndarray,
    scored: np.ndarray,
    rot: tuple[int, int, int, int],
    cfg: EngineConfig,
    n_fam: int | None = None,
    seed: int = 89_700_000,
) -> tuple[dict, np.ndarray, np.ndarray]:
    ok = scored & np.isfinite(zr)
    has_f = bool(np.isfinite(zf).any())
    kinds = ("PRICE", "VOL", "FLOW") if has_f else ("PRICE", "VOL")
    n_progs = sum(P * len(kinds) * len(W_POST_P) for P in PERIODS)
    l_struct = 1.0 + math.log2(max(1, n_progs))
    n = zr.size
    periods_arr = np.asarray(PERIODS, dtype=np.int64)
    kind_names = ("PRICE", "VOL", "FLOW")

    def _best(zr_u: np.ndarray, zf_u: np.ndarray) -> tuple[float, dict | None]:
        xp = np.where(ok, zr_u, 0.0)
        xv = np.where(ok, np.log(np.maximum(zr_u * zr_u, 1e-12)) + 1.27, 0.0)
        xf = np.where(ok & np.isfinite(zf_u), zf_u, 0.0) if has_f else np.zeros(0, dtype=np.float64)
        _, p_arr, ph_arr, k_arr, s_arr = _periodic_props_njit(ok, xp, xv, xf, has_f, periods_arr, K_PROP)
        Ar = fitting.screen_arrays(zr_u, nur)
        Af = fitting.screen_arrays(zf_u, nuf) if has_f else Ar
        best = (-np.inf, None)
        for idx_p in range(p_arr.size):
            P = int(p_arr[idx_p])
            ph = int(ph_arr[idx_p])
            kind = kind_names[int(k_arr[idx_p])]
            sgn = int(s_arr[idx_p])
            cand = np.arange(ph, n, P, dtype=np.int64)
            ticks = cand[ok[cand]]
            for w in W_POST_P:
                bars, _ = _episode_bars_njit(ticks, valid & ok, w, n)
                bars = np.unique(bars)
                if bars.size < 30:
                    continue
                if kind == "FLOW":
                    g = fitting.screen_gain(Af, bars, "LOC", sgn) + fitting.screen_gain(Ar, bars, "LOC", 0)
                    ker = "FLOW+" if sgn > 0 else "FLOW-"
                elif kind == "VOL":
                    g, ker = fitting.screen_gain(Ar, bars, "VOL"), "VOL"
                else:
                    g = fitting.screen_gain(Ar, bars, "LOC", sgn)
                    ker = "PRICE+" if sgn > 0 else "PRICE-"
                G = g - l_struct
                if G > best[0]:
                    best = (G, {"period_bars": P, "period_hours": P / 12.0, "phase_bar": ph,
                                "kernel": ker, "w_post": int(w), "bars": bars, "sign": sgn})
        return best

    def _exact_periodic(zc: np.ndarray, fc: np.ndarray, prog: dict) -> float:
        bars, ker = prog["bars"], prog["kernel"]
        one = np.ones(bars.size)
        if ker == "VOL":
            return float(fitting.fit(zc, nur, blk, scale_cols=[(bars, one)], prior_n0=cfg.prior_n0).total - l_struct)
        if ker.startswith("PRICE"):
            return float(fitting.fit(zc, nur, blk, loc_cols=[(bars, one)], loc_signs=[prog["sign"]], prior_n0=cfg.prior_n0).total - l_struct)
        return float(
            fitting.fit(fc, nuf, blk, loc_cols=[(bars, one)], loc_signs=[prog["sign"]], prior_n0=cfg.prior_n0).total
            + fitting.fit(zc, nur, blk, loc_cols=[(bars, one)], loc_signs=[0], prior_n0=cfg.prior_n0).total
            - l_struct
        )

    bpd, lo, hi, min_day = rot
    nf = int(n_fam or len(cfg.families))
    a_f = float(cfg.alpha) / max(1, nf)
    g1, prog1 = _best(zr, zf)
    ex1 = _exact_periodic(zr, zf, prog1) if (prog1 is not None and g1 > 0.0) else -1e9
    obs_p = g1 if (math.isfinite(g1) and g1 > 0.0 and ex1 > 0.0) else -1e9

    def _draw(j: int) -> dict[str, float]:
        rng = np.random.default_rng(seed + j)
        u_rand = rng.random(max(1, n // bpd))
        a, b = _rotate_pair_njit(zr, zf, scored, bpd, lo, hi, min_day, u_rand)
        return {"P": _best(a, b)[0]}

    vals_n, taus, ks, _, nplan, dec = nulls.run_sequential(
        {"P": obs_p}, _draw, a_f, tail_gpd={"frac": 0.1, "n0": 250}, need_positive=True,
    )
    nm, tau = vals_n["P"], taus["P"]
    steps, zc, fc = [], zr.copy(), zf.copy()
    for step_idx in range(int(cfg.max_steps)):
        if step_idx == 0:
            G, prog, ex = g1, prog1, ex1
        else:
            G, prog = _best(zc, fc)
            ex = _exact_periodic(zc, fc, prog) if (prog is not None and G > tau and G > 0.0) else -1e9
        if prog is None:
            break
        bars, ker = prog["bars"], prog["kernel"]
        one = np.ones(bars.size)
        acc = bool(G > tau and G > 0.0 and ex > 0.0)
        p_emp = float((1.0 + np.sum(nm >= G)) / (1.0 + nm.size)) if nm.size else 1.0
        p_use = dec["P"].get("p_tail") if (step_idx == 0 and dec["P"].get("p_tail") is not None) else p_emp
        rec = {k: v for k, v in prog.items() if k != "bars"}
        rec.update({"G_screen": float(G), "G_exact": float(ex) if ex > -1e8 else None, "accepted": acc, "p_first_step_null": p_use, "p": p_use})
        steps.append(rec)
        if not acc:
            break
        if ker == "VOL":
            zc = fitting.adjusted_z(zc, fitting.fit(zc, nur, blk, scale_cols=[(bars, one)], prior_n0=cfg.prior_n0))
        else:
            ls = prog["sign"] if ker.startswith("PRICE") else 0
            zc = fitting.adjusted_z(zc, fitting.fit(zc, nur, blk, loc_cols=[(bars, one)], loc_signs=[ls], prior_n0=cfg.prior_n0))
            if ker.startswith("FLOW"):
                fc = fitting.adjusted_z(fc, fitting.fit(fc, nuf, blk, loc_cols=[(bars, one)], loc_signs=[prog["sign"]], prior_n0=cfg.prior_n0))
    return (
        {"alpha_family": a_f, "tau": float(tau), "n_null": int(nm.size), "l_struct": l_struct,
         "decision": dec["P"], "steps": steps, "accepted": [x for x in steps if x["accepted"]]},
        zc, fc,
    )


# ---------------------------------------------------------------------------
# DATED (supports both LOC and VOL kernels)
# ---------------------------------------------------------------------------
DATED_WS = (6, 12, 24, 48)
DATED_ZONES = ("UTC", "NY", "LON")
DATED_MIN_TICKS = 3


def dated_heldout_gains(s: MarketStream, grids: dict, prog: dict, n: int, prior_n0: float = 30.0) -> np.ndarray:
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    z = np.asarray(grids["r"]["z"], dtype=np.float64)
    nu = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    tod, day_idx, flags = _zone_daysets(s, str(prog.get("zone", "UTC")))
    fl = flags.get(str(prog.get("day_set") or prog.get("dayset") or ""))
    if fl is None:
        return np.zeros(n, dtype=np.float64)
    ticks = np.flatnonzero((tod == int(prog["clock_bin"])) & fl[day_idx] & s.valid)
    w = int(prog["w_post"])
    parts = [np.arange(t + 1, min(n, t + w + 1), dtype=np.int64) for t in ticks if t + 1 < n]
    bars = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    if bars.size == 0:
        return np.zeros(n, dtype=np.float64)
    one = np.ones(bars.size)
    if prog.get("kernel", "LOC") == "VOL":
        return fitting.fit(z, nu, blk, scale_cols=[(bars, one)], prior_n0=prior_n0).bar_gains(n)
    return fitting.fit(z, nu, blk, loc_cols=[(bars, one)], loc_signs=[0], prior_n0=prior_n0).bar_gains(n)


def run_dated(
    s: MarketStream,
    zr: np.ndarray,
    nur: np.ndarray,
    blk: np.ndarray,
    valid: np.ndarray,
    cfg: EngineConfig,
    n_fam: int | None = None,
    seed: int = 89_700_031,
) -> dict:
    """DATED scanner with both LOC and VOL kernels (VOL transparently charged +1 bit)."""
    nur = np.where(np.isfinite(nur), nur, 5.0)
    A = fitting.screen_arrays(zr, nur)
    ok_resp = A["ok"] & (blk >= 0)
    cpsi = np.r_[0.0, np.cumsum(np.where(ok_resp, A["psi"], 0.0))]
    cinf = np.r_[0.0, np.cumsum(np.where(ok_resp, A["inf"], 0.0))]
    cpsv = np.r_[0.0, np.cumsum(np.where(ok_resp, A["psv"], 0.0))]
    cinv = np.r_[0.0, np.cumsum(np.where(ok_resp, A["inv"], 0.0))]
    n = zr.size
    ar = np.arange(n)
    ps, inf, psv, inv = {}, {}, {}, {}
    for w in DATED_WS:
        hi = np.minimum(ar + w + 1, n)
        lo = np.minimum(ar + 1, n)
        ps[w] = cpsi[hi] - cpsi[lo]
        inf[w] = cinf[hi] - cinf[lo]
        psv[w] = cpsv[hi] - cpsv[lo]
        inv[w] = cinv[hi] - cinv[lo]

    zones_data = {zn: _zone_daysets(s, zn) for zn in DATED_ZONES}
    daysets = ["FIRST_FRIDAY", "LAST_BUSINESS_DAY"]
    if all("DATED_COL" in zones_data[zn][2] for zn in DATED_ZONES):
        daysets.append("DATED_COL")
    kernels = ("LOC", "VOL") if cfg.dated_vol else ("LOC",)
    l_struct = 1.0 + math.log2(len(DATED_ZONES) * DAY * len(DATED_WS) * len(daysets) * len(kernels))
    ok_slot = np.asarray(valid, dtype=bool) & (blk >= 0)

    def _best(shift_days: int = 0) -> tuple[float, dict | None]:
        top = (-np.inf, None)
        for zn in DATED_ZONES:
            tod, day_idx, flags = zones_data[zn]
            for ds in daysets:
                fl = flags[ds]
                if shift_days:
                    fl = np.roll(fl, int(shift_days))
                tick_all = np.flatnonzero(ok_slot & fl[day_idx])
                if tick_all.size == 0:
                    continue
                tt = tod[tick_all]
                cnt = np.bincount(tt, minlength=DAY).astype(np.float64)
                for w in DATED_WS:
                    for ker in kernels:
                        sc = np.bincount(tt, weights=(psv if ker == "VOL" else ps)[w][tick_all], minlength=DAY)
                        im = np.bincount(tt, weights=(inv if ker == "VOL" else inf)[w][tick_all], minlength=DAY)
                        gain = np.full(DAY, -np.inf, dtype=np.float64)
                        elig = (im > 0.0) & (cnt >= DATED_MIN_TICKS)
                        if np.any(elig):
                            gain[elig] = sc[elig] ** 2 / (2.0 * im[elig]) / LN2 - 0.5 * np.log2(1.0 + im[elig]) - l_struct
                        j = int(np.argmax(gain))
                        if gain[j] > top[0]:
                            top = (float(gain[j]), {
                                "day_set": ds, "clock_bin": j, "zone": zn,
                                "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}",
                                "w_post": int(w), "kernel": ker, "n_ticks": int(cnt[j]),
                            })
        return top

    val, prog = _best(0)
    ex = None
    if prog is not None:
        tod, day_idx, flags = zones_data[prog["zone"]]
        ticks = np.flatnonzero((tod == int(prog["clock_bin"])) & flags[prog["day_set"]][day_idx] & valid)
        w = int(prog["w_post"])
        parts = [np.arange(t + 1, min(n, t + w + 1), dtype=np.int64) for t in ticks if t + 1 < n]
        bars = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
        if bars.size:
            one = np.ones(bars.size)
            if prog["kernel"] == "VOL":
                ex = float(fitting.fit(zr, nur, blk, scale_cols=[(bars, one)], prior_n0=cfg.prior_n0).total - l_struct)
            else:
                ex = float(fitting.fit(zr, nur, blk, loc_cols=[(bars, one)], loc_signs=[0], prior_n0=cfg.prior_n0).total - l_struct)
        else:
            ex = -l_struct

    nf = int(n_fam or len(cfg.families))
    a_f = float(cfg.alpha) / max(1, nf)
    rng = np.random.default_rng(seed)
    obs = val if (prog is not None and ex is not None and ex > 0.0) else -1e9
    shift = nulls.InOrder(lambda: int(rng.integers(7, 61)))
    vals_n, taus, ks, _, nplan, dec = nulls.run_sequential(
        {"D": obs},
        lambda j: {"D": _best(shift(j))[0]},
        a_f, tail_gpd=None, need_positive=True,
    )
    acc = bool(prog is not None and val > taus["D"] and val > 0.0 and ex is not None and ex > 0.0)
    p_use = dec["D"]["p_tail"] if dec["D"].get("p_tail") is not None else nulls.p_value(ks["D"], nplan)
    return {
        "alpha_family": a_f, "tau": float(taus["D"]), "n_null": int(vals_n["D"].size),
        "n_planned": nplan, "k": ks["D"], "p": float(p_use) if acc else None,
        "decision": dec["D"],
        "l_struct": l_struct, "best": prog, "G_screen": float(val) if math.isfinite(val) else None,
        "G_exact": ex, "I_exact": ex, "accepted": acc, "day_sets": daysets, "kernels": list(kernels),
    }


# ---------------------------------------------------------------------------
# STATE-X (zero-global, HAC LRV, HAR + vol + const rivals, split-null)
# ---------------------------------------------------------------------------
SX_HAR = (12, 48, 288, 864)
SX_R_OWN = ("TRET", "RLVL", "VREG", "SHOCK", "ZR1", "DD_", "BRK", "MAGAP")
SX_F_OWN = ("FLV1", "ZF1", "ABSF1", "EMAF", "INVD", "CF_ZF1", "CF_EMAF")
SX_SIGNED_PREFIX = ("TRET", "EMAF", "ZF1", "ZR1", "FLV1", "MAGAP", "X_")
SX_EVENT_PREFIX = ("BRK",)
SX_KCLASS = ("LOC", "FLOW", "VOL")


def _sx_kclass(ker: str) -> str:
    return "VOL" if ker == "VOL" else ("FLOW" if ker.startswith("FLOW") else "LOC")


def _round_step(x: np.ndarray) -> np.ndarray:
    """The round number (1, 2, 2.5 or 5 times a power of ten) nearest to ``x``, bar by bar, so no later price takes part."""
    ten = 10.0 ** np.floor(np.log10(x))
    nice = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
    mid = np.sqrt(nice[1:] * nice[:-1])
    q = np.isfinite(ten)
    return np.where(q, nice[np.searchsorted(mid, np.where(q, x / ten, 1.0))], np.nan) * ten


def _sx_state_vars(s: MarketStream, zr: np.ndarray, zf: np.ndarray, cfg: EngineConfig) -> dict[str, np.ndarray]:
    n = s.r.size
    r0 = np.where(np.isfinite(s.r), s.r, 0.0)
    f0 = np.where(np.isfinite(s.f), s.f, 0.0)
    cr = np.r_[0.0, np.cumsum(r0)]
    out: dict[str, np.ndarray] = {}
    for W in (12, 36, 72, 288, 864, 1440):
        v = np.full(n, np.nan, dtype=np.float64)
        if W < n:
            v[W:] = cr[W:n] - cr[: n - W]
        out[f"TRET_{W}"] = v
    if s.has_flow:
        for H in (12, 48, 144):
            a = 1.0 - 0.5 ** (1.0 / H)
            out[f"EMAF_{H}"] = pd.Series(f0).ewm(alpha=a, adjust=False).mean().shift(1).to_numpy(dtype=np.float64)
        out["FLV1"] = np.r_[np.nan, np.where(np.isfinite(s.f), s.f, np.nan)[:-1]]
        out["ZF1"] = np.r_[np.nan, np.asarray(zf, dtype=np.float64)[:-1]]
        out["ABSF1"] = np.abs(out["ZF1"])
    out["ZR1"] = np.r_[np.nan, np.asarray(zr, dtype=np.float64)[:-1]]
    close = np.asarray(s.close, dtype=np.float64)
    if np.isfinite(close).any():
        lastc = np.r_[np.nan, close[:-1]]
        for frac in (0.005, 0.01, 0.025):
            step = _round_step(np.where(lastc > 0, lastc, np.nan) * frac)
            out[f"RLVL_{frac}"] = (lastc / step) - np.round(lastc / step)
        lc = pd.Series(np.log(np.where(close > 0, close, np.nan))).ffill()
        prev_max = lc.shift(2).rolling(288, min_periods=144).max().to_numpy()
        prev_min = lc.shift(2).rolling(288, min_periods=144).min().to_numpy()
        last_lc = lc.shift(1).to_numpy()
        out["BRKH_288"] = 1e4 * (last_lc - prev_max)
        out["BRKL_288"] = 1e4 * (last_lc - prev_min)
        lc_np = lc.to_numpy(dtype=np.float64)
        for W in (864, 2016):
            mx = lc.rolling(W, min_periods=W // 2).max().to_numpy(dtype=np.float64)
            dd = np.full(n, np.nan, dtype=np.float64)
            dd[1:] = 1e4 * (lc_np[:-1] - mx[:-1])
            out[f"DD_{W}"] = dd
        if cfg.statex_magap:
            for H in (12, 48, 288):
                a = 1.0 - 0.5 ** (1.0 / H)
                ema = lc.ewm(alpha=a, adjust=False, ignore_na=True).mean().to_numpy()
                out[f"MAGAP_{H}"] = np.r_[np.nan, 1e4 * (lc_np - ema)[:-1]]
    rv_c = np.r_[np.nan, np.sqrt(np.convolve(r0 ** 2, np.ones(48), "full")[: max(0, n - 1)] / 48.0)]
    if rv_c.size == n:
        medrv = np.array([np.nanmedian(rv_c[max(0, t - 8640) : t]) if t > 288 else np.nan for t in range(0, n, 288)], dtype=np.float64)
        medrv = np.repeat(medrv, 288)[:n]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["VREG"] = np.where(medrv > 0.0, rv_c / medrv, np.nan)
    if cfg.statex_exo:
        for c, x in s.exo.items():
            xa = np.asarray(x, dtype=np.float64)
            if xa.size == n and np.isfinite(xa).sum() > 2000:
                out["X_" + c[2:]] = np.r_[np.nan, xa[:-1]]
    for excl in cfg.statex_exclude:
        out.pop(excl, None)
    return out


def _sx_crossings(v: np.ndarray, blk: np.ndarray, nblk: int, level, upper: bool, valid: np.ndarray) -> np.ndarray:
    if level == "evt":
        th = np.where(blk >= 0, 0.0, np.nan)
    else:
        q = 1.0 - float(level) if upper else float(level)
        thr = np.full(nblk + 1, np.nan, dtype=np.float64)
        fin = np.isfinite(v)
        for b in range(nblk):
            x = v[(blk < b) & fin]
            if x.size >= 2000:
                thr[b] = float(np.quantile(x, q))
        th = thr[np.clip(blk, 0, nblk)]
    beyond = (v > th) if upper else (v < th)
    beyond &= np.isfinite(th) & np.isfinite(v) & (blk >= 0) & valid
    return np.flatnonzero(beyond & ~np.r_[False, beyond[:-1]])


def _sx_signed_ep(ticks: np.ndarray, signs: np.ndarray, valid: np.ndarray, w: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    acc: dict[int, float] = {}
    for t, sg in zip(ticks, signs):
        if not math.isfinite(sg) or sg == 0.0:
            continue
        k, u = 0, int(t)
        while k < w and u < n:
            if valid[u]:
                acc[u] = acc.get(u, 0.0) + float(sg)
                k += 1
            u += 1
    bars = np.array(sorted(u for u, val in acc.items() if val != 0.0), dtype=np.int64)
    dirs = np.sign(np.array([acc[u] for u in bars], dtype=np.float64)) if bars.size else np.zeros(0, dtype=np.float64)
    return bars, dirs


def _sx_vol_har(z: np.ndarray, blk: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    n = z.size
    fin = np.isfinite(z)
    c2 = np.r_[0.0, np.cumsum(np.where(fin, z * z, 0.0))]
    cn = np.r_[0.0, np.cumsum(fin.astype(np.float64))]
    cols = []
    for w in SX_HAR:
        if w >= n:
            continue
        v = np.full(n, np.nan, dtype=np.float64)
        cnt = cn[w:n] - cn[: n - w]
        m2 = (c2[w:n] - c2[: n - w]) / np.maximum(cnt, 1.0)
        v[w:] = np.where(cnt >= max(3, w // 4), np.log(np.maximum(m2, 1e-6)), np.nan)
        idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
        cols.append((idx, v[idx]))
    return cols


def _sx_flow_vol_rivals(zf: np.ndarray, blk: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Causal flow-activity volatility rivals (|zf_{t-1}| + lagged flow-vol HAR) for STATE-X VOL."""
    n = zf.size
    cols = _sx_vol_har(zf, blk)
    if n > 1:
        af1 = np.r_[np.nan, np.clip(np.abs(zf[:-1]), 0.0, 6.0)]
        idx = np.flatnonzero(np.isfinite(af1) & (blk >= 0))
        if idx.size:
            cols.append((idx, af1[idx]))
    return cols


def run_statex(
    s: MarketStream,
    zr: np.ndarray,
    nur: np.ndarray,
    zf: np.ndarray,
    nuf: np.ndarray,
    blk: np.ndarray,
    nblk: int,
    valid: np.ndarray,
    cfg: EngineConfig,
    n_fam: int | None = None,
    seed: int = 89_700_007,
) -> dict:
    """Zero-global STATE-X scanner with HAC LRV, HAR+vol+const rivals, and split-null."""
    nur = np.where(np.isfinite(nur), nur, 5.0)
    nuf = np.where(np.isfinite(nuf), nuf, 5.0)
    n = zr.size
    has_f = bool(s.has_flow and np.isfinite(zf).any())
    har = []
    if has_f:
        cz = np.r_[0.0, np.cumsum(np.where(np.isfinite(zf), zf, 0.0))]
        for w in SX_HAR:
            if w < n:
                v = np.full(n, np.nan, dtype=np.float64)
                v[w:] = cz[w:n] - cz[: n - w]
                idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
                har.append((idx, v[idx]))
    if cfg.statex_const_rival:
        idx_c = np.flatnonzero(blk >= 0)
        har.append((idx_c, np.ones(idx_c.size)))
    vol_r = _sx_vol_har(zr, blk) if cfg.vol_rival else []
    vol_f = _sx_vol_har(zf, blk) if (cfg.vol_rival and has_f) else []
    if cfg.vol_rival and has_f:
        vol_r = vol_r + _sx_flow_vol_rivals(zf, blk)
    fr_r = fitting.fit(zr, nur, blk, loc_cols=har, loc_signs=[0] * len(har), scale_cols=vol_r, prior_n0=cfg.prior_n0)
    base_r = fr_r.total
    zr_res = fitting.adjusted_z(zr, fr_r)
    Ar = fitting.screen_arrays(zr_res, nur)
    if has_f:
        fr_f = fitting.fit(zf, nuf, blk, loc_cols=har, loc_signs=[0] * len(har), scale_cols=vol_f, prior_n0=cfg.prior_n0)
        base_f = fr_f.total
        zf_res = fitting.adjusted_z(zf, fr_f)
        Af = fitting.screen_arrays(zf_res, nuf)
    else:
        base_f = 0.0
        Af = Ar

    allm = blk >= 0
    wposts = tuple(cfg.statex_wposts)
    levels = tuple(cfg.statex_levels)
    lrv: dict[tuple[str, int], float] = {}
    if cfg.statex_hac:
        lr_r = fitting.lrv_ratios(Ar, allm, wposts)
        lrv.update({("r" + k, w): v for (k, w), v in lr_r.items()})
        if has_f:
            lr_f = fitting.lrv_ratios(Af, allm, wposts)
            lrv.update({("f" + k, w): v for (k, w), v in lr_f.items()})

    svars = _sx_state_vars(s, zr, zf, cfg)
    if not svars:
        return {"accepted": False, "accepted_list": [], "best": None, "note": "no states"}

    def _sides_of(nm: str, v: np.ndarray) -> tuple[str, ...]:
        if nm == "ABSF1":
            return ("upper",)
        fin = v[np.isfinite(v)]
        is_sg = cfg.statex_signed and nm.startswith(SX_SIGNED_PREFIX) and bool(fin.size and fin.min() < 0 < fin.max())
        return ("upper", "lower", "abs") if is_sg else ("upper", "lower")

    def _levels_of(nm: str) -> tuple:
        return levels + (("evt",) if (cfg.statex_event_levels and nm.startswith(SX_EVENT_PREFIX)) else ())

    def _kernels_of(nm: str, side: str) -> tuple[str, ...]:
        if side == "abs":
            return ("SIGN+", "SIGN-", "VOL")
        if has_f:
            return ("PRICE+", "PRICE-", "FLOW+", "FLOW-", "VOL")
        return ("PRICE+", "PRICE-", "VOL")

    n_progs = sum(
        1 for nm, v in svars.items() for lv in _levels_of(nm) for sd in _sides_of(nm, v)
        if not (lv == "evt" and sd == "abs") for _ in _kernels_of(nm, sd) for _ in wposts
    )
    l_struct = 1.0 + math.log2(max(1, n_progs))
    kclasses = SX_KCLASS if has_f else ("LOC", "VOL")

    # Episode bars are computed once on the real states: the null shifts them and needs no new quantiles
    r_psi = np.where(Ar["ok"], Ar["psi"], 0.0)
    r_inf = np.where(Ar["ok"], Ar["inf"], 0.0)
    r_psv = np.where(Ar["ok"], Ar["psv"], 0.0)
    r_inv = np.where(Ar["ok"], Ar["inv"], 0.0)
    f_psi = np.where(Af["ok"], Af["psi"], 0.0) if has_f else np.zeros(0, dtype=np.float64)
    f_inf = np.where(Af["ok"], Af["inf"], 0.0) if has_f else np.zeros(0, dtype=np.float64)

    ep_bar_chunks: list[np.ndarray] = []
    ep_dir_chunks: list[np.ndarray] = []
    ep_is_sign_l: list[bool] = []
    ep_mask_l: list[int] = []
    ep_lrv_rloc_l: list[float] = []
    ep_lrv_rvol_l: list[float] = []
    ep_lrv_floc_l: list[float] = []
    top: dict[str, list] = {c: [] for c in kclasses}
    cnt = 0

    for nm, v in svars.items():
        sides = _sides_of(nm, v)
        av = np.abs(v) if "abs" in sides else None
        for lv in _levels_of(nm):
            for sd in sides:
                if lv == "evt" and sd == "abs":
                    continue
                ticks = _sx_crossings(av if sd == "abs" else v, blk, nblk, lv, True if sd == "abs" else (sd == "upper"), valid)
                if ticks.size < 10:
                    continue
                kers = _kernels_of(nm, sd)
                for w in wposts:
                    keep, last_end = [], -1
                    for t in ticks:
                        if t > last_end:
                            keep.append(int(t))
                            last_end = int(t) + w
                    keep_a = np.asarray(keep, dtype=np.int64)
                    bars = np.unique(_episode_bars_njit(keep_a, valid, w, n)[0])
                    if bars.size < 30:
                        continue
                    mk = 0
                    sign_bars = None
                    sign_dirs = None
                    sign_mk = 0
                    for ker in kers:
                        if ker == "VOL" and cfg.own_vol_background and nm.startswith(SX_R_OWN):
                            continue
                        if ker.startswith("FLOW") and cfg.own_flow_background and nm.startswith(SX_F_OWN):
                            continue
                        pdirs = None
                        pbars = bars
                        if ker.startswith("SIGN"):
                            if sign_bars is None:
                                sgn_t = np.sign(v[keep_a])
                                sign_bars, sign_dirs = _sx_signed_ep(keep_a, sgn_t, valid, w, n)
                            sgn_mul = 1.0 if ker.endswith("+") else -1.0
                            pbars = sign_bars
                            pdirs = sign_dirs * sgn_mul
                            sign_mk |= 32 if ker.endswith("+") else 64
                            ob = Ar["ok"][pbars] if pbars.size else np.zeros(0, dtype=bool)
                            bb, dd = pbars[ob], pdirs[ob]
                            i_ = float(np.sum(Ar["inf"][bb])) if bb.size else 0.0
                            s_ = float(np.sum(dd * Ar["psi"][bb])) if bb.size else 0.0
                            g = (s_ * s_ / (2.0 * i_ * lrv.get(("rLOC", w), 1.0)) / LN2 - 0.5 * np.log2(1.0 + i_)) if (s_ > 0.0 and i_ > 0.0) else 0.0
                        elif ker == "VOL":
                            mk |= 1
                            g = fitting.screen_gain(Ar, bars, "VOL", lrv=lrv.get(("rVOL", w), 1.0))
                        elif ker.startswith("PRICE"):
                            mk |= 2 if ker.endswith("+") else 4
                            g = fitting.screen_gain(Ar, bars, "LOC", 1 if ker.endswith("+") else -1, lrv=lrv.get(("rLOC", w), 1.0))
                        else:
                            sg = 1 if ker.endswith("+") else -1
                            mk |= 8 if sg > 0 else 16
                            g = (
                                fitting.screen_gain(Af, bars, "LOC", sg, lrv=lrv.get(("fLOC", w), 1.0))
                                + fitting.screen_gain(Ar, bars, "LOC", 0, lrv=lrv.get(("rLOC", w), 1.0))
                            )
                        val = g - l_struct
                        cnt += 1
                        item = (val, cnt, {"state": nm, "level": lv, "side": sd, "kernel": ker, "w_post": int(w), "episodes": len(keep), "bars": pbars, "dirs": pdirs})
                        hp = top[_sx_kclass(ker)]
                        if len(hp) < 5:
                            heapq.heappush(hp, item)
                        elif val > hp[0][0]:
                            heapq.heapreplace(hp, item)
                    if mk:
                        ep_bar_chunks.append(bars)
                        ep_dir_chunks.append(np.zeros(bars.size, dtype=np.float64))
                        ep_is_sign_l.append(False)
                        ep_mask_l.append(mk)
                        ep_lrv_rloc_l.append(lrv.get(("rLOC", w), 1.0))
                        ep_lrv_rvol_l.append(lrv.get(("rVOL", w), 1.0))
                        ep_lrv_floc_l.append(lrv.get(("fLOC", w), 1.0))
                    if sign_mk and sign_bars is not None and sign_bars.size:
                        ep_bar_chunks.append(sign_bars)
                        ep_dir_chunks.append(sign_dirs)
                        ep_is_sign_l.append(True)
                        ep_mask_l.append(sign_mk)
                        ep_lrv_rloc_l.append(lrv.get(("rLOC", w), 1.0))
                        ep_lrv_rvol_l.append(1.0)
                        ep_lrv_floc_l.append(1.0)

    def _exact(pr: dict) -> float:
        bars, ker = pr["bars"], pr["kernel"]
        one = np.ones(bars.size)
        if ker == "VOL":
            g = fitting.fit(zr, nur, blk, loc_cols=har, loc_signs=[0] * len(har), scale_cols=vol_r + [(bars, one)], prior_n0=cfg.prior_n0).total - base_r
        elif ker.startswith("SIGN"):
            g = fitting.fit(zr, nur, blk, loc_cols=har + [(bars, pr["dirs"])], loc_signs=[0] * len(har) + [1], scale_cols=vol_r, prior_n0=cfg.prior_n0).total - base_r
        elif ker.startswith("PRICE"):
            g = fitting.fit(zr, nur, blk, loc_cols=har + [(bars, one)], loc_signs=[0] * len(har) + [1 if ker.endswith("+") else -1], scale_cols=vol_r, prior_n0=cfg.prior_n0).total - base_r
        else:
            sg = 1 if ker.endswith("+") else -1
            g = (
                fitting.fit(zf, nuf, blk, loc_cols=har + [(bars, one)], loc_signs=[0] * len(har) + [sg], scale_cols=vol_f, prior_n0=cfg.prior_n0).total - base_f
                + fitting.fit(zr, nur, blk, loc_cols=har + [(bars, one)], loc_signs=[0] * len(har) + [0], scale_cols=vol_r, prior_n0=cfg.prior_n0).total - base_r
            )
        return float(g - l_struct)

    scr = {c: sorted(top[c], key=lambda it: -it[0]) for c in kclasses}
    # EXACT-FIRST per class: skip null draws for classes whose screen winner <= 0 or exact MAP <= 0
    obs_ex = {c: ([(_exact(scr[c][0][2]), scr[c][0])] if (scr[c] and scr[c][0][0] > 0.0) else []) for c in kclasses}
    obs = {c: (scr[c][0][0] if (obs_ex[c] and obs_ex[c][0][0] > 0.0) else -1e9) for c in kclasses}
    nf = int(n_fam or len(cfg.families))
    a_f = float(cfg.alpha) / max(1, nf)
    rng = np.random.default_rng(seed)

    if ep_bar_chunks:
        ep_ptr = np.r_[0, np.cumsum([b.size for b in ep_bar_chunks])].astype(np.int64)
        ep_bars = np.concatenate(ep_bar_chunks).astype(np.int64)
        ep_dirs = np.concatenate(ep_dir_chunks).astype(np.float64)
        ep_is_sign = np.asarray(ep_is_sign_l, dtype=np.bool_)
        ep_mask = np.asarray(ep_mask_l, dtype=np.int64)
        ep_lrv_rloc = np.asarray(ep_lrv_rloc_l, dtype=np.float64)
        ep_lrv_rvol = np.asarray(ep_lrv_rvol_l, dtype=np.float64)
        ep_lrv_floc = np.asarray(ep_lrv_floc_l, dtype=np.float64)
    else:
        ep_ptr = np.zeros(1, dtype=np.int64)
        ep_bars = np.zeros(0, dtype=np.int64)
        ep_dirs = np.zeros(0, dtype=np.float64)
        ep_is_sign = np.zeros(0, dtype=np.bool_)
        ep_mask = np.zeros(0, dtype=np.int64)
        ep_lrv_rloc = np.zeros(0, dtype=np.float64)
        ep_lrv_rvol = np.zeros(0, dtype=np.float64)
        ep_lrv_floc = np.zeros(0, dtype=np.float64)

    shift = nulls.InOrder(lambda: int(rng.integers(7, 61)))

    def _draw(j: int) -> dict[str, float]:
        sh = (shift(j) * DAY) % n
        bl, bf, bv = _statex_score_shift_njit(
            sh, n, ep_ptr, ep_bars, ep_dirs, ep_is_sign, ep_mask,
            ep_lrv_rloc, ep_lrv_rvol, ep_lrv_floc,
            r_psi, r_inf, r_psv, r_inv, f_psi, f_inf, has_f, l_struct,
        )
        out_d = {"LOC": bl, "VOL": bv}
        if has_f:
            out_d["FLOW"] = bf
        return out_d

    vals_n, taus, ks, _, nplan, dec = nulls.run_sequential(
        obs, _draw, a_f / len(kclasses), tail_gpd=None, need_positive=True,
    )
    acc_list = []
    for c in kclasses:
        if obs_ex[c] and obs[c] > taus[c] and obs[c] > 0.0 and obs_ex[c][0][0] > 0.0:
            e, it = obs_ex[c][0]
            nm = vals_n[c]
            p_v = dec[c].get("p_tail") if dec[c].get("p_tail") is not None else float((1.0 + np.sum(nm >= obs[c])) / (1.0 + nm.size))
            acc_list.append({
                "class": c, "I_exact": float(e), "I_screen": float(it[0]), "tau": float(taus[c]), "p": p_v,
                "program": {k: v for k, v in it[2].items() if k not in ("bars", "dirs")},
                "bars": it[2]["bars"],
            })
    acc_list.sort(key=lambda d: -d["I_exact"])
    best = acc_list[0] if acc_list else None
    return {
        "alpha_family": a_f, "split_null": True, "l_struct": l_struct,
        "tau": {c: float(taus[c]) for c in kclasses},
        "n_null": {c: int(vals_n[c].size) for c in kclasses},
        "best": best["program"] if best else None,
        "I_exact": best["I_exact"] if best else None,
        "p": best["p"] if best else None,
        "accepted": bool(acc_list), "accepted_list": acc_list,
    }


def _sx_episodes_from_var(
    v: np.ndarray,
    prog: dict,
    blk: np.ndarray,
    nblk: int,
    valid: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute refractory STATE-X episode bars (and directions for SIGN kernels) from state array ``v``."""
    side = str(prog["side"])
    lv = prog["level"]
    ker = str(prog.get("kernel", ""))
    w = int(prog["w_post"])
    use_v = np.abs(v) if side == "abs" else v
    upper = True if side == "abs" else (side == "upper")
    ticks = _sx_crossings(use_v, blk, nblk, lv, upper, valid)
    keep: list[int] = []
    last_end = -1
    for t in ticks:
        if t > last_end:
            keep.append(int(t))
            last_end = int(t) + w
    if not keep:
        return np.zeros(0, dtype=np.int64), None
    keep_a = np.asarray(keep, dtype=np.int64)
    if ker.startswith("SIGN"):
        bars, d0 = _sx_signed_ep(keep_a, np.sign(v[keep_a]), valid, w, n)
        if bars.size == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        mul = 1.0 if ker.endswith("+") else -1.0
        return bars, d0 * mul
    bars = np.unique(_episode_bars_njit(keep_a, valid, w, n)[0])
    return bars, None


def statex_program_episodes(
    s: MarketStream,
    grids: dict,
    prog: dict,
    cfg: EngineConfig,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Recompute full-stream STATE-X episode bars and optional SIGN directions from ``grids``."""
    zr = np.asarray(grids["r"]["z"], dtype=np.float64)
    zf = np.asarray(grids["f"]["z"], dtype=np.float64)
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    nblk = max(1, int(blk.max()) + 1)
    svars = _sx_state_vars(s, zr, zf, cfg)
    var = svars.get(str(prog["state"]))
    if var is None:
        return np.zeros(0, dtype=np.int64), None
    return _sx_episodes_from_var(var, prog, blk, nblk, s.valid, s.ts.size)


def _fast_single_col_gain_sum(
    z_t: np.ndarray,
    nu_t: np.ndarray,
    blk: np.ndarray,
    nblk: int,
    bars: np.ndarray,
    vals: np.ndarray,
    is_vol: bool,
    sgn: int,
    prior_n0: float,
    mask: np.ndarray,
) -> float:
    if bars.size == 0:
        return 0.0
    m = np.isfinite(z_t[bars]) & (blk[bars] >= 0) & np.isfinite(vals) & (vals != 0.0)
    if not np.any(m):
        return 0.0
    bm = bars[m]
    vm = vals[m]
    o = np.argsort(bm, kind="mergesort")
    bm_s = bm[o]
    vm_s = vm[o]
    n = z_t.size
    if bm_s.size > 1 and np.any(bm_s[1:] == bm_s[:-1]):
        if is_vol:
            fr = fitting.fit(z_t, nu_t, blk, scale_cols=[(bm_s, vm_s)], prior_n0=prior_n0)
        else:
            fr = fitting.fit(z_t, nu_t, blk, loc_cols=[(bm_s, vm_s)], loc_signs=[int(sgn)], prior_n0=prior_n0)
        return float(fr.bar_gains(n)[mask].sum())
    nub = nu_t[bm_s]
    if prior_n0 > 0.0:
        vmed = float(np.median(nub))
        p0 = (prior_n0 * 2.0 * vmed / (vmed + 3.0)) if is_vol else (prior_n0 * (vmed + 1.0) / (vmed + 3.0))
        prec = np.array([max(p0, 1.0)], dtype=np.float64)
    else:
        prec = np.ones(1, dtype=np.float64)
    kl = 0 if is_vol else 1
    signs_arr = np.array([0 if is_vol else int(sgn)], dtype=np.int64)
    _, gains, _ = fitting._prequential(
        z_t[bm_s], nub, blk[bm_s], vm_s[:, None].copy(), kl, signs_arr, nblk, prec,
    )
    return float(gains[mask[bm_s]].sum())


def statex_confirm(
    s: MarketStream,
    grids: dict,
    prog: dict,
    conf_mask: np.ndarray,
    alpha_c: float,
    seed: int,
    cfg: EngineConfig,
) -> tuple[float, float, tuple[float, float]]:
    """Confirm one STATE-X program on ``conf_mask`` with full-stream crossings, HAR+vol+const rivals,
    SIGN direction handling, dual-factor FLOW scoring, and whole-day shift null."""
    zr = np.asarray(grids["r"]["z"], dtype=np.float64)
    nur = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    has_f = bool(s.has_flow and "f" in grids and np.isfinite(grids["f"]["z"]).any())
    zf = np.asarray(grids["f"]["z"], dtype=np.float64) if has_f else np.full(zr.size, np.nan)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0) if has_f else np.full(zr.size, 5.0)
    n = zr.size
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    nblk = max(1, int(blk.max()) + 1)

    har: list[tuple[np.ndarray, np.ndarray]] = []
    if has_f:
        cz = np.r_[0.0, np.cumsum(np.where(np.isfinite(zf), zf, 0.0))]
        for w in SX_HAR:
            if w < n:
                v = np.full(n, np.nan, dtype=np.float64)
                v[w:] = cz[w:n] - cz[: n - w]
                idx = np.flatnonzero(np.isfinite(v) & (blk >= 0))
                har.append((idx, v[idx]))
    if cfg.statex_const_rival:
        idx_c = np.flatnonzero(blk >= 0)
        har.append((idx_c, np.ones(idx_c.size)))
    vol_r = _sx_vol_har(zr, blk) if cfg.vol_rival else []
    vol_f = _sx_vol_har(zf, blk) if (cfg.vol_rival and has_f) else []
    if cfg.vol_rival and has_f:
        vol_r = vol_r + _sx_flow_vol_rivals(zf, blk)
    zr_res = fitting.adjusted_z(zr, fitting.fit(zr, nur, blk, loc_cols=har, loc_signs=[0] * len(har), scale_cols=vol_r, prior_n0=cfg.prior_n0))
    zf_res = (
        fitting.adjusted_z(zf, fitting.fit(zf, nuf, blk, loc_cols=har, loc_signs=[0] * len(har), scale_cols=vol_f, prior_n0=cfg.prior_n0))
        if has_f
        else zf
    )

    var = _sx_state_vars(s, zr, zf, cfg).get(str(prog["state"]))
    if var is None:
        return -1.0, 1.0, (-1.0, -1.0)
    ker = str(prog.get("kernel", ""))
    if ker.startswith("FLOW") and not has_f:
        return -1.0, 1.0, (-1.0, -1.0)
    sgn = 1 if ker.endswith("+") else (-1 if ker.endswith("-") else 0)

    cix = np.flatnonzero(conf_mask)
    h1 = np.zeros(n, dtype=bool)
    h2 = np.zeros(n, dtype=bool)
    if cix.size:
        h1[cix[: cix.size // 2]] = True
        h2[cix[cix.size // 2 :]] = True

    bars0, dirs0 = _sx_episodes_from_var(var, prog, blk, nblk, s.valid, n)
    if bars0.size == 0:
        return -1.0, 1.0, (-1.0, -1.0)
    one0 = np.ones(bars0.size, dtype=np.float64)

    def _eval_shifted(shift_bars: int, mask: np.ndarray) -> float:
        bars = (bars0 + shift_bars) % n if shift_bars else bars0
        if dirs0 is not None:
            return _fast_single_col_gain_sum(zr_res, nur, blk, nblk, bars, dirs0, False, 1, cfg.prior_n0, mask) - 1.0
        if ker == "VOL":
            return _fast_single_col_gain_sum(zr_res, nur, blk, nblk, bars, one0, True, 0, cfg.prior_n0, mask) - 1.0
        if ker.startswith("PRICE"):
            return _fast_single_col_gain_sum(zr_res, nur, blk, nblk, bars, one0, False, sgn, cfg.prior_n0, mask) - 1.0
        gf = _fast_single_col_gain_sum(zf_res, nuf, blk, nblk, bars, one0, False, sgn, cfg.prior_n0, mask)
        gr = _fast_single_col_gain_sum(zr_res, nur, blk, nblk, bars, one0, False, 0, cfg.prior_n0, mask)
        return gf + gr - 1.0

    G = _eval_shifted(0, conf_mask)
    g1 = _eval_shifted(0, h1)
    g2 = _eval_shifted(0, h2)
    if not (G > 0.0):
        return float(G), 1.0, (float(g1), float(g2))

    n_null = nulls.n_max(alpha_c)
    rng = np.random.default_rng(seed)
    shift = nulls.InOrder(lambda: int(rng.integers(7, 61)))
    vals_n, taus, ks, _, _, dec = nulls.run_sequential(
        {"C": float(G)},
        lambda j: {"C": _eval_shifted(shift(j) * DAY, conf_mask)},
        alpha_c,
        n=n_null,
        tail_gpd=None,
        need_positive=True,
    )
    if G > taus["C"]:
        p_tail = dec["C"].get("p_tail")
        p_ret = float(p_tail) if p_tail is not None else float((1.0 + ks["C"]) / (1.0 + max(1, vals_n["C"].size)))
    else:
        p_ret = 1.0
    return float(G), p_ret, (float(g1), float(g2))


def dated_confirm(
    s: MarketStream,
    grids: dict,
    prog: dict,
    conf_mask: np.ndarray,
    alpha_c: float,
    seed: int,
    cfg: EngineConfig,
) -> tuple[float, float, tuple[float, float]]:
    """Confirm one DATED program on ``conf_mask`` using local whole-day shifts (7..60 days)."""
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    nblk = max(1, int(blk.max()) + 1)
    z = np.asarray(grids["r"]["z"], dtype=np.float64)
    nu = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    n = z.size
    tod, day_idx, flags = _zone_daysets(s, str(prog.get("zone", "UTC")))
    ds = str(prog.get("day_set") or prog.get("dayset") or "")
    fl0 = flags.get(ds)
    if fl0 is None:
        return -1.0, 1.0, (-1.0, -1.0)
    cbin = int(prog["clock_bin"])
    w = int(prog["w_post"])
    is_vol = prog.get("kernel", "LOC") == "VOL"

    cix = np.flatnonzero(conf_mask)
    h1 = np.zeros(n, dtype=bool)
    h2 = np.zeros(n, dtype=bool)
    if cix.size:
        h1[cix[: cix.size // 2]] = True
        h2[cix[cix.size // 2 :]] = True

    def _eval_shift(shift_days: int, mask: np.ndarray) -> float:
        fl = np.roll(fl0, int(shift_days)) if shift_days else fl0
        ticks = np.flatnonzero((tod == cbin) & fl[day_idx] & s.valid)
        parts = [np.arange(t + 1, min(n, t + w + 1), dtype=np.int64) for t in ticks if t + 1 < n]
        bars = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
        if bars.size == 0:
            return -1.0
        one = np.ones(bars.size, dtype=np.float64)
        return _fast_single_col_gain_sum(z, nu, blk, nblk, bars, one, is_vol, 0, cfg.prior_n0, mask) - 1.0

    G = _eval_shift(0, conf_mask)
    g1 = _eval_shift(0, h1)
    g2 = _eval_shift(0, h2)
    if not (G > 0.0):
        return float(G), 1.0, (float(g1), float(g2))

    n_null = nulls.n_max(alpha_c)
    rng = np.random.default_rng(seed)
    shift = nulls.InOrder(lambda: int(rng.integers(7, 61)))
    vals_n, taus, ks, _, _, dec = nulls.run_sequential(
        {"C": float(G)},
        lambda j: {"C": _eval_shift(shift(j), conf_mask)},
        alpha_c,
        n=n_null,
        tail_gpd=None,
        need_positive=True,
    )
    if G > taus["C"]:
        p_tail = dec["C"].get("p_tail")
        p_ret = float(p_tail) if p_tail is not None else float((1.0 + ks["C"]) / (1.0 + max(1, vals_n["C"].size)))
    else:
        p_ret = 1.0
    return float(G), p_ret, (float(g1), float(g2))

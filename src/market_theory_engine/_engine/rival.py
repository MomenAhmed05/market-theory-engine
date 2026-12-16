# pyright: reportAttributeAccessIssue=false
"""Information-matched rival R(phi).

For an actor whose trigger uses feature phi (feature arrays: phi[t] uses bars t-w .. t-1, so it is known before bar
t), the rival R(phi) is the GENERIC use of the same information: at each block start phi's past values (bars before
the block, pre-sample included) are cut into NBIN = 10 quantile bins; on every scored bar of a factor the rival has
one LOCATION and one LOG-SCALE coefficient per bin (bin indicator columns). Same prequential plug-in code as every
actor: coefficients of block b fitted on entries of blocks < b, independent N(0, 1) priors on the RMS-scaled columns
(an indicator column has RMS 1), MAP, gains in bits.
Pooled actors (one coefficient shared by several streams) get a pooled rival: bins cut per stream, one coefficient
per bin shared by all streams (same information as the actor).
Structure cost of R(phi): 1 + log2(number of legal (feature, window) pairs on the stream).
Two numbers per state-triggered actor a (all in bits; L = total code, lower is better):
  H = L(B* + R) - L(B* + a)          (> 0: the typed actor beats the generic use of its own trigger information)
  I = L(B* + R) - L(B* + R + a)      (> 0: the actor adds something the generic model does not have)
L(B* + R + a) is fitted JOINTLY (rival bins and actor columns together) by the exact specialised fitter below: bin
indicators are disjoint, so the gradient and Hessian cost O(entries x (2 + actor columns)^2) per Newton step."""
import math

import numpy as np
from numba import njit

from . import fitting

NBIN = 10
MAX_IT = 50
TOL = 1e-10


@njit(cache=True)
def _map_binned(z, nu, binid, Xa, kl, p, nbin, active, theta0):
    """MAP on entries [0, p). theta = [beta_0..beta_{nbin-1}, gamma_0..gamma_{nbin-1}, actor (kl loc, rest scale)].
    Xa: SCALED actor columns (entries x Ka). active: mask over all parameters (inactive held at 0)."""
    Ka = Xa.shape[1]
    D = 2 * nbin + Ka
    th = theta0.copy()
    for c in range(D):
        if not active[c]:
            th[c] = 0.0
    idx = np.empty(2 + Ka, np.int64)
    loc = np.empty(2 + Ka, np.bool_)
    val = np.empty(2 + Ka)
    for _ in range(MAX_IT):
        g = np.zeros(D)
        H = np.zeros((D, D))
        Fm = np.zeros((D, D))
        for c in range(D):
            g[c] = -th[c] if active[c] else 0.0
            H[c, c] = -1.0
            Fm[c, c] = 1.0
        for i in range(p):
            n = 0
            k = binid[i]
            if k >= 0:
                if active[k]:
                    idx[n] = k
                    loc[n] = True
                    val[n] = 1.0
                    n += 1
                if active[nbin + k]:
                    idx[n] = nbin + k
                    loc[n] = False
                    val[n] = 1.0
                    n += 1
            for c in range(Ka):
                x = Xa[i, c]
                if x != 0.0 and active[2 * nbin + c]:
                    idx[n] = 2 * nbin + c
                    loc[n] = c < kl
                    val[n] = x
                    n += 1
            if n == 0:
                continue
            eta = 0.0
            kap = 0.0
            for j in range(n):
                if loc[j]:
                    eta += th[idx[j]] * val[j]
                else:
                    kap += th[idx[j]] * val[j]
            v = nu[i]
            ek = math.exp(-kap)
            u = (z[i] - eta) * ek
            d = v + u * u
            q = (v + 1.0) * u / d
            qp = (v + 1.0) * (v - u * u) / (d * d)
            dle = q * ek
            dlk = q * u - 1.0
            hee = -qp * ek * ek
            hek = -qp * u * ek - q * ek
            hkk = -qp * u * u - q * u
            fee = ek * ek * (v + 1.0) / (v + 3.0)
            fkk = 2.0 * v / (v + 3.0)
            for a in range(n):
                ia = idx[a]
                g[ia] += (dle if loc[a] else dlk) * val[a]
                for b in range(n):
                    ib = idx[b]
                    w = val[a] * val[b]
                    if loc[a] and loc[b]:
                        H[ia, ib] += hee * w
                        Fm[ia, ib] += fee * w
                    elif (not loc[a]) and (not loc[b]):
                        H[ia, ib] += hkk * w
                        Fm[ia, ib] += fkk * w
                    else:
                        H[ia, ib] += hek * w
        if fitting._neg_def(H):
            step = fitting._solve(-H, g)
        else:
            step = fitting._solve(Fm, g)
        mx = 0.0
        for c in range(D):
            if not active[c]:
                step[c] = 0.0
            step[c] = min(1.0, max(-1.0, step[c]))
            th[c] += step[c]
            mx = max(mx, abs(step[c]))
        if mx < TOL:
            break
    return th


@njit(cache=True)
def _prequential_binned(z, nu, bb, binid, nbin, Xraw, kl, signs, nblk, use_rival):
    m, Ka = Xraw.shape
    D = 2 * nbin + Ka
    gains = np.zeros(m)
    coefs = np.zeros((nblk, D))
    ss = np.zeros(Ka)
    cnt = np.zeros(Ka)
    th = np.zeros(D)
    Xs = np.empty((m, Ka))
    p = 0
    for b in range(nblk):
        while p < m and bb[p] < b:
            for c in range(Ka):
                if Xraw[p, c] != 0.0:
                    ss[c] += Xraw[p, c] * Xraw[p, c]
                    cnt[c] += 1.0
            p += 1
        s = np.ones(Ka)
        for c in range(Ka):
            if cnt[c] > 0 and ss[c] > 0.0:
                s[c] = math.sqrt(ss[c] / cnt[c])
        if p > 0:
            for i in range(p):
                for c in range(Ka):
                    Xs[i, c] = Xraw[i, c] / s[c]
            active = np.ones(D, np.bool_)
            if not use_rival:
                for c in range(2 * nbin):
                    active[c] = False
            for _ in range(Ka + 1):
                th = _map_binned(z, nu, binid, Xs, kl, p, nbin, active, th)
                changed = False
                for c in range(kl):
                    j = 2 * nbin + c
                    if active[j] and signs[c] != 0 and th[j] * signs[c] < 0.0:
                        active[j] = False
                        th[j] = 0.0
                        changed = True
                if not changed:
                    break
            for c in range(2 * nbin):
                coefs[b, c] = th[c]
            for c in range(Ka):
                coefs[b, 2 * nbin + c] = th[2 * nbin + c] / s[c]
    for i in range(m):
        b = bb[i]
        eta = 0.0
        kap = 0.0
        k = binid[i]
        if k >= 0:
            eta += coefs[b, k]
            kap += coefs[b, nbin + k]
        for c in range(Ka):
            if c < kl:
                eta += coefs[b, 2 * nbin + c] * Xraw[i, c]
            else:
                kap += coefs[b, 2 * nbin + c] * Xraw[i, c]
        gains[i] = (fitting._lt((z[i] - eta) * math.exp(-kap), nu[i]) - kap - fitting._lt(z[i], nu[i])) / fitting.LN2
    return gains, coefs


def decile_bins(feat, blk, nblk, nbin=NBIN):
    """Bin id per bar from the quantile cut points of feat over bars with block < b (pre-sample included); -1 where feat
    is not finite or no past value exists."""
    feat = np.asarray(feat, np.float64)
    out = np.full(feat.size, -1, np.int64)
    order = np.argsort(blk, kind="stable")
    past = []
    lv = np.arange(1, nbin) / nbin
    bs = np.asarray(blk)
    start = 0
    srt = bs[order]
    for b in range(nblk):
        # past values = bars with block < b
        while start < order.size and srt[start] < b:
            v = feat[order[start]]
            if np.isfinite(v):
                past.append(v)
            start += 1
        if not past:
            continue
        cuts = np.quantile(np.asarray(past), lv)
        sel = np.flatnonzero(bs == b)
        x = feat[sel]
        ok = np.isfinite(x)
        out[sel[ok]] = np.searchsorted(cuts, x[ok], side="right")
    return out


def prepare(members, factor):
    """members: list of dicts {z, nu, blk, bins, cols} for ONE factor (cols = actor columns [(kind, idx, vals, sign)]).
    Returns entry arrays sorted by block for the specialised fitter (pooled over members)."""
    Z, V, B, K, X = [], [], [], [], []
    ka_loc = None
    for mbr in members:
        z, nu, blk, bins = mbr["z"], mbr["nu"], mbr["blk"], mbr["bins"]
        loc = [(i, v, s) for k, i, v, s in mbr["cols"] if k == "loc"]
        sc = [(i, v, s) for k, i, v, s in mbr["cols"] if k == "scale"]
        ka_loc = len(loc) if ka_loc is None else ka_loc
        n = z.size
        dense = np.zeros((len(loc) + len(sc), n))
        for c, (idx, val, _s) in enumerate(loc + sc):
            idx = np.asarray(idx, np.int64)
            dense[c, idx] += np.broadcast_to(np.asarray(val, np.float64), idx.shape)
        use = np.isfinite(z) & (blk >= 0) & ((bins >= 0) | (np.abs(dense).sum(axis=0) > 0))
        e = np.flatnonzero(use)
        Z.append(z[e]); V.append(np.asarray(nu, np.float64)[e]); B.append(blk[e]); K.append(bins[e]); X.append(dense[:, e].T)
    Z, V, B, K, X = (np.concatenate(a) for a in (Z, V, B, K, X))
    o = np.argsort(B, kind="stable")
    return Z[o], V[o], B[o].astype(np.int64), K[o].astype(np.int64), np.ascontiguousarray(X[o]), ka_loc or 0


def gain(members, factor, signs, with_rival, with_actor, nblk):
    """Total gain (bits) on one factor of R, a or R + a for the given members."""
    mm = [dict(m, cols=m["cols"] if with_actor else []) for m in members]
    Z, V, B, K, X, kl = prepare(mm, factor)
    if not with_rival:
        K = np.full(K.size, -1, np.int64)
    sg = np.zeros(X.shape[1], np.int64)
    if with_actor and kl:
        sg[:kl] = np.asarray(signs[:kl], np.int64)
    g, _ = _prequential_binned(Z, V, B, K, NBIN, X, kl, sg, nblk, with_rival)
    return float(g.sum())


def h_and_i(per_factor, l_struct_actor, l_struct_rival, nblk, with_global=False):
    """per_factor = {factor: (members, signs)}. Returns gains and H, I (bits). with_global: also the GLOBAL rival R0
    (one location + one log-scale coefficient on every scored bar, i.e. a recalibration of the baseline density), so
    that the rival's gain splits into a global part (gain_R0) and a state part (gain_R - gain_R0)."""
    gR = gA = gRA = gR0 = 0.0
    for fac, (members, signs) in per_factor.items():
        gR += gain(members, fac, signs, True, False, nblk)
        gA += gain(members, fac, signs, False, True, nblk)
        gRA += gain(members, fac, signs, True, True, nblk)
        if with_global:
            m0 = [dict(m, bins=np.where(m["bins"] >= 0, 0, -1)) for m in members]
            gR0 += gain(m0, fac, signs, True, False, nblk)
    H = (gA - l_struct_actor) - (gR - l_struct_rival)
    I = gRA - gR - l_struct_actor
    out = {"gain_R": gR, "gain_a": gA, "gain_R_plus_a": gRA, "L_struct_a": l_struct_actor,
           "L_struct_R": l_struct_rival, "H": H, "I": I}
    if with_global:
        out.update({"gain_R0_global": gR0, "gain_R_state_part": gR - gR0})
    return out

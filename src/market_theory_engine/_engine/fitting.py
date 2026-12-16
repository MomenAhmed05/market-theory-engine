# pyright: reportAttributeAccessIssue=false
"""Joint prequential MAP fitter for several columns at once.

Model on one factor. For a scored bar t (finite z, block >= 0), with location columns x_l and log-scale columns v_s:
    eta_t = sum_l beta_l x_l(t),   kappa_t = sum_s gamma_s v_s(t),
    density  t_nu((z_t - eta_t) / e^kappa_t) / (sigma_t e^kappa_t)   (z = baseline residual; sigma cancels in gains)
Prequential rule: the coefficients used on block b are fitted on entries of blocks 0 .. b-1 only (block -1 =
pre-sample is never an entry). At each block start every column is scaled by its RMS over its nonzero past entries
(s = 1 if none), and the SCALED coefficients get independent N(0, 1) priors (the same as prior N(0, 1/s^2) on the
raw coefficient). MAP by Newton steps with the full Hessian (warm start from the previous block); when the Hessian
is not negative definite, a Fisher-scoring step (expected information) is used instead; every step component is
clamped to [-1, 1]; at most 50 iterations; stop when the largest step < 1e-10.
SIGN RULE: a location column may carry sign +1 or -1 (signed kernel PRICE(+/-)); in a block where its fitted
coefficient has the other sign, that column is dropped for the block (coefficient 0) and the others are refitted
without it; repeated until every kept signed column has its own sign. Unsigned columns (sign 0) are always kept.
Gain of bar t (bits) = [log density with the block's effects - log density without effects] / ln 2 (the log-scale
case includes the Jacobian -kappa). Bars where every column is 0 have gain 0.

API:  fit(z, nu, blk, loc_cols=(), scale_cols=(), loc_signs=None, prior_prec=None) -> Fit
      columns are (bar indices, values) pairs on the bar grid of z; values of 0 or bars without a finite z or with
      block < 0 are ignored."""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

LN2 = math.log(2.0)
MAX_IT = 50
TOL = 1e-10
# PSEUDO-OBSERVATION prior: when > 0, every scaled coefficient gets prior
# precision PRIOR_N0 x (per-entry Fisher information of a Student-t at the median nu): location (nu+1)/(nu+3), log-scale
# 2 nu/(nu+3). A column with n past entries is then shrunk toward 0 by about n / (n + PRIOR_N0): strong at the cold
# start, negligible later. 0 = the plain N(0, 1) prior. Set per process by run_world (cfg 'prior_n0'); an
# explicit prior_prec argument always wins.
PRIOR_N0 = 0.0
MIN_PAST = 0      # burn-in in bars (process-wide, set from cfg 'fit_min_past' by run_world)


@njit(cache=True)
def _lt(u, nu):
    return -(nu + 1.0) / 2.0 * math.log1p(u * u / nu)


@njit(cache=True)
def _solve(H, g):
    """Solve H x = g for a small dense symmetric H (Gaussian elimination with partial pivoting)."""
    k = g.size
    A = H.copy()
    b = g.copy()
    for i in range(k):
        piv = i
        for r in range(i + 1, k):
            if abs(A[r, i]) > abs(A[piv, i]):
                piv = r
        if piv != i:
            for c in range(k):
                tmp = A[i, c]
                A[i, c] = A[piv, c]
                A[piv, c] = tmp
            tmp = b[i]
            b[i] = b[piv]
            b[piv] = tmp
        d = A[i, i]
        if d == 0.0:
            # exactly singular system (seen: E3O+G stops_plus_margin_3, Fisher path,
            # block 1 = one month of past data, info-rival decile column 31). It used to raise ZeroDivisionError
            # and kill the world; now NO Newton step is taken (the current estimate is kept). Only runs that crashed
            # before change: every result computed without the error is bit-identical.
            return np.zeros(k)
        for r in range(i + 1, k):
            f = A[r, i] / d
            for c in range(i, k):
                A[r, c] -= f * A[i, c]
            b[r] -= f * b[i]
    x = np.zeros(k)
    for i in range(k - 1, -1, -1):
        s = b[i]
        for c in range(i + 1, k):
            s -= A[i, c] * x[c]
        x[i] = s / A[i, i]
    return x


@njit(cache=True)
def _neg_def(H):
    """True iff the symmetric matrix H is negative definite (Cholesky of -H succeeds)."""
    k = H.shape[0]
    L = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1):
            s = -H[i, j]
            for m in range(j):
                s -= L[i, m] * L[j, m]
            if i == j:
                if s <= 0.0:
                    return False
                L[i, i] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return True


@njit(cache=True)
def _map(z, nu, X, kl, p, active, theta0, prec):
    """MAP of the scaled coefficients theta (first kl = location, rest = log-scale) on entries [0, p), columns with
    active[c] = False held at 0. X holds SCALED column values (entries x columns). prec[c] = prior precision of the
    scaled coefficient c (1 = the N(0, 1) prior; other settings use 1 / tau^2)."""
    K = X.shape[1]
    th = theta0.copy()
    for c in range(K):
        if not active[c]:
            th[c] = 0.0
    for _ in range(MAX_IT):
        g = np.zeros(K)
        H = np.zeros((K, K))
        F = np.zeros((K, K))
        for c in range(K):
            if active[c]:
                g[c] = -th[c] * prec[c]
                H[c, c] = -prec[c]
                F[c, c] = prec[c]
            else:
                H[c, c] = -1.0
                F[c, c] = 1.0
        for i in range(p):
            eta = 0.0
            kap = 0.0
            for c in range(kl):
                eta += th[c] * X[i, c]
            for c in range(kl, K):
                kap += th[c] * X[i, c]
            v = nu[i]
            ek = math.exp(-kap)
            u = (z[i] - eta) * ek
            d = v + u * u
            q = (v + 1.0) * u / d
            qp = (v + 1.0) * (v - u * u) / (d * d)
            dl_eta = q * ek
            dl_kap = q * u - 1.0
            h_ee = -qp * ek * ek
            h_ek = -qp * u * ek - q * ek
            h_kk = -qp * u * u - q * u
            f_ee = ek * ek * (v + 1.0) / (v + 3.0)
            f_kk = 2.0 * v / (v + 3.0)
            for a in range(K):
                if not active[a]:
                    continue
                xa = X[i, a]
                if xa == 0.0:
                    continue
                la = a < kl
                g[a] += (dl_eta if la else dl_kap) * xa
                for b in range(K):
                    if not active[b]:
                        continue
                    xb = X[i, b]
                    if xb == 0.0:
                        continue
                    lb = b < kl
                    if la and lb:
                        H[a, b] += h_ee * xa * xb
                        F[a, b] += f_ee * xa * xb
                    elif (not la) and (not lb):
                        H[a, b] += h_kk * xa * xb
                        F[a, b] += f_kk * xa * xb
                    else:
                        H[a, b] += h_ek * xa * xb
        if _neg_def(H):
            step = _solve(-H, g)
        else:
            step = _solve(F, g)
        mx = 0.0
        for c in range(K):
            if not active[c]:
                step[c] = 0.0
            if step[c] > 1.0:
                step[c] = 1.0
            elif step[c] < -1.0:
                step[c] = -1.0
            th[c] += step[c]
            if abs(step[c]) > mx:
                mx = abs(step[c])
        if mx < TOL:
            break
    return th


@njit(cache=True)
def _prequential(z, nu, bb, Xraw, kl, signs, nblk, prec):
    """Entries in time order (bb nondecreasing, >= 0). Returns raw per-block coefficients (nblk x K), per-entry gains
    (bits), per-block scales (nblk x K) and the observed information diagonal-free covariance of the last block."""
    m, K = Xraw.shape
    coef = np.zeros((nblk, K))
    scale = np.ones((nblk, K))
    gains = np.zeros(m)
    ss = np.zeros(K)
    cnt = np.zeros(K)
    th = np.zeros(K)
    Xs = np.empty((m, K))
    p = 0
    for b in range(nblk):
        while p < m and bb[p] < b:
            for c in range(K):
                if Xraw[p, c] != 0.0:
                    ss[c] += Xraw[p, c] * Xraw[p, c]
                    cnt[c] += 1.0
            p += 1
        s = np.ones(K)
        for c in range(K):
            if cnt[c] > 0 and ss[c] > 0.0:
                s[c] = math.sqrt(ss[c] / cnt[c])
        for c in range(K):
            scale[b, c] = s[c]
        if p > 0:
            for i in range(p):
                for c in range(K):
                    Xs[i, c] = Xraw[i, c] / s[c]
            active = np.ones(K, np.bool_)
            for _ in range(K + 1):                          # sign rule: drop wrong-signed columns, refit
                th = _map(z, nu, Xs, kl, p, active, th, prec)
                changed = False
                for c in range(kl):
                    if active[c] and signs[c] != 0 and th[c] * signs[c] < 0.0:
                        active[c] = False
                        th[c] = 0.0
                        changed = True
                if not changed:
                    break
            for c in range(K):
                coef[b, c] = th[c] / s[c]
    for i in range(m):
        b = bb[i]
        eta = 0.0
        kap = 0.0
        for c in range(kl):
            eta += coef[b, c] * Xraw[i, c]
        for c in range(kl, K):
            kap += coef[b, c] * Xraw[i, c]
        gains[i] = (_lt((z[i] - eta) * math.exp(-kap), nu[i]) - kap - _lt(z[i], nu[i])) / LN2
    return coef, gains, scale


@dataclass
class Fit:
    bars: np.ndarray          # entry bars (time order)
    coef: np.ndarray          # raw per-block coefficients, nblk x (n_loc + n_scale); block b uses blocks < b
    gains: np.ndarray         # per-entry gains (bits)
    scale: np.ndarray         # per-block RMS scales of the columns
    n_loc: int
    eta: "np.ndarray | None" = None    # per-entry location effect (raw units of z) used by the prequential code
    kap: "np.ndarray | None" = None    # per-entry log-scale effect

    @property
    def total(self):
        return float(self.gains.sum())

    def bar_gains(self, n):
        out = np.zeros(n)
        out[self.bars] = self.gains
        return out


def design(z, blk, loc_cols=(), scale_cols=()):
    """Union of entry bars (finite z, block >= 0, some column nonzero) and the raw design matrix."""
    cols = list(loc_cols) + list(scale_cols)
    n = z.size
    dense = np.zeros((len(cols), n))
    for c, (idx, val) in enumerate(cols):
        idx = np.asarray(idx, np.int64)
        val = np.broadcast_to(np.asarray(val, np.float64), idx.shape)
        ok = np.isfinite(val)
        dense[c, idx[ok]] += val[ok]                     # repeated bars add (not used by the standard families)
    use = np.isfinite(z) & (blk >= 0) & (np.abs(dense).sum(axis=0) > 0)
    bars = np.flatnonzero(use)
    return bars, np.ascontiguousarray(dense[:, bars].T)


def fit(z, nu, blk, loc_cols=(), scale_cols=(), loc_signs=None, prior_prec=None):
    """prior_prec: optional per-column prior precision of the SCALED coefficients (default all 1)."""
    z = np.asarray(z, np.float64)
    blk = np.asarray(blk, np.int64)
    nblk = int(blk.max()) + 1
    bars, X = design(z, blk, loc_cols, scale_cols)
    kl = len(loc_cols)
    signs = np.zeros(X.shape[1], np.int64)
    if loc_signs is not None:
        signs[:kl] = np.asarray(loc_signs, np.int64)
    if bars.size == 0:
        K = X.shape[1]
        return Fit(bars, np.zeros((nblk, K)), np.zeros(0), np.ones((nblk, K)), kl)
    prec0 = None
    if PRIOR_N0 > 0:
        v = float(np.nanmedian(np.asarray(nu, np.float64)[bars]))
        v = v if np.isfinite(v) else 5.0
        prec0 = np.r_[np.full(kl, PRIOR_N0 * (v + 1.0) / (v + 3.0)),
                      np.full(X.shape[1] - kl, PRIOR_N0 * 2.0 * v / (v + 3.0))]
        prec0 = np.maximum(prec0, 1.0)
    if prior_prec is not None:
        prec = np.asarray(prior_prec, np.float64)
        if prec0 is not None:
            # the cold-start prior (PRIOR_N0 > 0) was skipped whenever a caller passed explicit priors (rival
            # fits): with one past day (288 bars) and 36 columns the MAP diverged (scale theta 2.9, -286,454 bits
            # in block 1, then an exactly singular Fisher system). Now: elementwise the stronger of the two priors.
            prec = np.maximum(prec, prec0)
    elif prec0 is not None:
        prec = prec0
    else:
        prec = np.ones(X.shape[1])
    coef, gains, scale = _prequential(z[bars], np.asarray(nu, np.float64)[bars], blk[bars], X, kl, signs, nblk, prec)
    if MIN_PAST > 0:
        # when the first scored block has only a stub of past
        # data (a world whose train part starts late in a month: block 0 = 1 day after the presample), the block-1
        # coefficients swing wildly (+-400 bits for one level program in a noise world). Burn-in: blocks whose past
        # holds fewer than MIN_PAST finite bars of THIS series score 0 bits in every fit (rival and program alike);
        # depends on the data only, never on the columns. MIN_PAST = 0: unchanged.
        fin = np.isfinite(z) & (blk >= 0)
        per = np.bincount(blk[fin], minlength=nblk + 1)
        past = np.r_[0, np.cumsum(per)][: nblk + 1]
        gains = np.where(past[blk[bars]] < MIN_PAST, 0.0, gains)
    cb = coef[blk[bars]]
    eta = np.sum(cb[:, :kl] * X[:, :kl], axis=1)
    kap = np.sum(cb[:, kl:] * X[:, kl:], axis=1)
    return Fit(bars, coef, gains, scale, kl, eta, kap)


def adjusted_z(z, fitres):
    """Residuals after a fitted program's prequential effects: z' = (z - eta) e^-kappa on its entry bars (screening only)."""
    z2 = np.array(z, np.float64, copy=True)
    if fitres.bars.size:
        z2[fitres.bars] = (z2[fitres.bars] - fitres.eta) * np.exp(-fitres.kap)
    return z2

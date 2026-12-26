"""Zero-global joint prequential MAP fitter + screen helpers for Student-t residuals.

Prequential rule: block b coefficients are fitted strictly on blocks 0 .. b-1 (block -1 = pre-sample).
At each block start, columns are RMS-scaled over nonzero past entries and given independent N(0, 1/prec)
priors (with optional cold-start pseudo-observation precision ``prior_n0`` passed explicitly, zero
module globals).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit

LN2 = math.log(2.0)
MAX_IT = 50
TOL = 1e-10


@njit(cache=True, nogil=True)
def _lt(u: float, nu: float) -> float:
    return -(nu + 1.0) / 2.0 * math.log1p(u * u / nu)


@njit(cache=True, nogil=True)
def _solve(H: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Solve H x = g for small dense symmetric H (Gaussian elimination with partial pivoting)."""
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


@njit(cache=True, nogil=True)
def _neg_def(H: np.ndarray) -> bool:
    """True iff symmetric H is negative definite (Cholesky of -H succeeds)."""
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


@njit(cache=True, nogil=True)
def _map(
    z: np.ndarray,
    nu: np.ndarray,
    X: np.ndarray,
    kl: int,
    p: int,
    active: np.ndarray,
    theta0: np.ndarray,
    prec: np.ndarray,
) -> np.ndarray:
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
        step = _solve(-H, g) if _neg_def(H) else _solve(F, g)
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


@njit(cache=True, nogil=True)
def _prequential(
    z: np.ndarray,
    nu: np.ndarray,
    bb: np.ndarray,
    Xraw: np.ndarray,
    kl: int,
    signs: np.ndarray,
    nblk: int,
    prec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            for _ in range(K + 1):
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
    bars: np.ndarray
    coef: np.ndarray
    gains: np.ndarray
    scale: np.ndarray
    n_loc: int
    eta: np.ndarray | None = None
    kap: np.ndarray | None = None

    @property
    def total(self) -> float:
        return float(self.gains.sum())

    def bar_gains(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        out[self.bars] = self.gains
        return out


def design(
    z: np.ndarray,
    blk: np.ndarray,
    loc_cols: tuple | list = (),
    scale_cols: tuple | list = (),
) -> tuple[np.ndarray, np.ndarray]:
    cols = list(loc_cols) + list(scale_cols)
    n = z.size
    dense = np.zeros((len(cols), n), dtype=np.float64)
    for c, (idx, val) in enumerate(cols):
        idx_a = np.asarray(idx, dtype=np.int64)
        if idx_a.size == 0:
            continue
        val_a = np.broadcast_to(np.asarray(val, dtype=np.float64), idx_a.shape)
        ok = np.isfinite(val_a) & (idx_a >= 0) & (idx_a < n)
        dense[c, idx_a[ok]] += val_a[ok]
    use = np.isfinite(z) & (blk >= 0) & (np.abs(dense).sum(axis=0) > 0)
    bars = np.flatnonzero(use)
    return bars, np.ascontiguousarray(dense[:, bars].T)


def fit(
    z: np.ndarray,
    nu: np.ndarray,
    blk: np.ndarray,
    loc_cols: tuple | list = (),
    scale_cols: tuple | list = (),
    loc_signs: tuple | list | np.ndarray | None = None,
    prior_prec: np.ndarray | None = None,
    prior_n0: float = 30.0,
    min_past: int = 0,
) -> Fit:
    """Zero-global joint prequential Student-t MAP fit."""
    z_a = np.asarray(z, dtype=np.float64)
    blk_a = np.asarray(blk, dtype=np.int64)
    nblk = int(blk_a.max()) + 1 if blk_a.size else 1
    nblk = max(nblk, 1)
    bars, X = design(z_a, blk_a, loc_cols, scale_cols)
    kl = len(loc_cols)
    signs = np.zeros(X.shape[1], dtype=np.int64)
    if loc_signs is not None and kl > 0:
        signs[:kl] = np.asarray(loc_signs, dtype=np.int64)
    if bars.size == 0:
        K = X.shape[1]
        return Fit(bars, np.zeros((nblk, K)), np.zeros(0), np.ones((nblk, K)), kl)
    nu_a = np.asarray(nu, dtype=np.float64)
    prec0 = None
    if prior_n0 > 0.0:
        v = float(np.nanmedian(nu_a[bars]))
        v = v if math.isfinite(v) else 5.0
        prec0 = np.r_[
            np.full(kl, prior_n0 * (v + 1.0) / (v + 3.0)),
            np.full(X.shape[1] - kl, prior_n0 * 2.0 * v / (v + 3.0)),
        ]
        prec0 = np.maximum(prec0, 1.0)
    if prior_prec is not None:
        prec = np.asarray(prior_prec, dtype=np.float64)
        if prec0 is not None:
            prec = np.maximum(prec, prec0)
    elif prec0 is not None:
        prec = prec0
    else:
        prec = np.ones(X.shape[1], dtype=np.float64)
    nu_b = np.where(np.isfinite(nu_a[bars]), nu_a[bars], 5.0)
    coef, gains, scale = _prequential(z_a[bars], nu_b, blk_a[bars], X, kl, signs, nblk, prec)
    if min_past > 0:
        fin = np.isfinite(z_a) & (blk_a >= 0)
        per = np.bincount(blk_a[fin], minlength=nblk + 1)
        past = np.r_[0, np.cumsum(per)][: nblk + 1]
        gains = np.where(past[blk_a[bars]] < min_past, 0.0, gains)
    cb = coef[blk_a[bars]]
    eta = np.sum(cb[:, :kl] * X[:, :kl], axis=1)
    kap = np.sum(cb[:, kl:] * X[:, kl:], axis=1)
    return Fit(bars, coef, gains, scale, kl, eta, kap)


def adjusted_z(z: np.ndarray, fitres: Fit) -> np.ndarray:
    """Residuals after a fitted program's prequential effects: z' = (z - eta) e^-kappa."""
    z2 = np.array(z, dtype=np.float64, copy=True)
    if fitres.bars.size and fitres.eta is not None and fitres.kap is not None:
        z2[fitres.bars] = (z2[fitres.bars] - fitres.eta) * np.exp(-fitres.kap)
    return z2


def screen_arrays(z: np.ndarray, nu: np.ndarray) -> dict[str, np.ndarray]:
    """Per-bar score and expected information of Student-t log density at zero effect."""
    zz = np.where(np.isfinite(z), z, 0.0)
    nn = np.where(np.isfinite(nu), nu, 5.0)
    return {
        "psi": (nn + 1.0) * zz / (nn + zz * zz),
        "inf": (nn + 1.0) / (nn + 3.0),
        "psv": (nn + 1.0) * zz * zz / (nn + zz * zz) - 1.0,
        "inv": 2.0 * nn / (nn + 3.0),
        "ok": np.isfinite(z),
    }


def lrv_ratios(A: dict[str, np.ndarray], mask: np.ndarray, wposts: tuple[int, ...] | list[int]) -> dict[tuple[str, int], float]:
    """Long-run variance ratio (HAC) for non-overlapping w-bar blocks, floored at 1.0."""
    out: dict[tuple[str, int], float] = {}
    for key, col in (("LOC", "psi"), ("VOL", "psv")):
        x = np.where(A["ok"] & mask, A[col], np.nan)
        fin = np.isfinite(x)
        if not fin.any():
            for w in wposts:
                out[(key, int(w))] = 1.0
            continue
        x = x - float(np.nanmean(x))
        v1 = float(np.nanvar(x))
        for w in wposts:
            wi = int(w)
            m = (x.size // wi) * wi
            if m <= 0 or v1 <= 0.0:
                out[(key, wi)] = 1.0
                continue
            blk_x = x[:m].reshape(-1, wi)
            cnt = np.sum(np.isfinite(blk_x), axis=1)
            ok = cnt == wi
            if ok.sum() > 20:
                blocks = np.sum(blk_x[ok], axis=1)
                r = float(np.var(blocks) / (wi * v1))
            else:
                r = 1.0
            out[(key, wi)] = max(1.0, r)
    return out


def screen_gain(A: dict[str, np.ndarray], bars: np.ndarray, kind: str, sign: int = 0, lrv: float = 1.0) -> float:
    """Likelihood-ratio screen statistic in bits minus 0.5 log2(1 + info)."""
    b = bars[A["ok"][bars]]
    if b.size == 0:
        return 0.0
    if kind == "VOL":
        s, i = float(A["psv"][b].sum()), float(A["inv"][b].sum())
    else:
        s, i = float(A["psi"][b].sum()), float(A["inf"][b].sum())
        if sign and np.sign(s) != sign:
            return 0.0
    if i <= 0.0:
        return 0.0
    return float(s * s / (2.0 * i * max(lrv, 1.0)) / LN2 - 0.5 * math.log2(1.0 + i))

"""Multi-horizon Student-t scale model for daily (and coarser) bars.

Today's scale is a non-negative mix of past averages of the absolute move over 1, 5, 22, 66 and 250 bars and
the whole past, plus separate terms for falls (1, 5, 22 bars) and rises (5 bars). Weights and the tail are fitted
by maximum likelihood on earlier bars only. No recursion inside the fit, so it is fast.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma

_SPANS = (1.0, 5.0, 22.0, 66.0, 250.0)
_DOWN = (1.0, 5.0, 22.0)
_UP = (5.0,)
_W0 = np.array([0.05, 0.03, 0.15, 0.25, 0.15, 0.1, 0.02, 0.05, 0.05, 0.02], dtype=np.float64)
_SEED = 60
NU_LO = 2.1
# weights learned once from 31 futures markets of all kinds, 1988 to 1999; a short history leans on them
PRIOR = np.array([0.16, 0.0, 0.0, 0.61, 0.191, 0.08, 0.0, 0.022, 0.008, 0.0], dtype=np.float64)
_MOVE_CAP = 30.0     # a move above 30 times the usual size (nearly always a broken price) counts as 30 times


@njit(cache=True, nogil=True)
def _ewm_past(a: np.ndarray, lam: float, h0: float) -> np.ndarray:
    """out[t] = exponential average of a[0..t-1] (strictly earlier bars); length len(a) + 1."""
    out = np.empty(a.shape[0] + 1, dtype=np.float64)
    v = h0
    for t in range(a.shape[0]):
        out[t] = v
        v = lam * v + (1.0 - lam) * a[t]
    out[a.shape[0]] = v
    return out


def _lam(span: float) -> float:
    return 1.0 - (2.0 / (span + 1.0) if span > 1.0 else 1.0)


@njit(cache=True, nogil=True)
def _caps(u: np.ndarray, head: float) -> np.ndarray:
    """_MOVE_CAP times the mean of the earlier (limited) values of u."""
    out = np.empty_like(u)
    s, n = 50.0 * head, 50.0
    for t in range(u.shape[0]):
        out[t] = _MOVE_CAP * s / n if s > 0 else np.inf
        s += min(u[t], out[t])
        n += 1.0
    return out


def limited(e: np.ndarray, n_train: int) -> np.ndarray:
    """Moves for the memory of the model: one broken price must not keep the forecast too high for years."""
    u = np.abs(np.where(np.isfinite(e), e, 0.0))
    first = u[: min(288, n_train)]
    first = first[first > 0]
    if not first.size:
        return e
    caps = _caps(u, float(np.minimum(first, _MOVE_CAP * np.median(first)).mean()))
    return np.clip(e, -caps, caps)


def features(e: np.ndarray) -> np.ndarray:
    """(len(e) + 1, 10) matrix: row t uses e[0..t-1] only; the last row is the forecast after the last bar."""
    u = np.abs(np.where(np.isfinite(e), e, 0.0))
    neg = np.where(e < 0, u, 0.0) * 2.0
    pos = np.where(e > 0, u, 0.0) * 2.0
    head = u[:_SEED].mean() if u.size else 1.0
    h0 = float(head) + 1e-12
    base = np.r_[head, np.cumsum(u) / np.arange(1, u.size + 1)]
    cols = [base]
    for src, spans in ((u, _SPANS), (neg, _DOWN), (pos, _UP)):
        cols.extend(_ewm_past(src, _lam(s), h0) for s in spans)
    return np.column_stack(cols)


def fit(F: np.ndarray, e: np.ndarray, start: np.ndarray | None = None, ridge: float = 0.0) -> dict:
    """F[t] and e[t] for the training bars. Returns weights, tail and the size used to make weights unit free."""
    v = float(np.mean(np.abs(e))) + 1e-12
    Fe = F / v
    z = e / v
    z2 = z * z
    k = F.shape[1]
    n = e.size

    def obj(q):
        w = q[:k]
        nu = NU_LO + math.exp(q[k])
        s = Fe @ w + 1e-4
        h = s * s
        r = z2 / h
        ll = (math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
              - np.log(s) - 0.5 * (nu + 1.0) * np.log1p(r / nu))
        dh = -0.5 / h + 0.5 * (nu + 1.0) * r / (h * (nu + r))
        dnu = (0.5 * (digamma(0.5 * (nu + 1.0)) - digamma(0.5 * nu) - 1.0 / nu)
               - 0.5 * np.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * (nu + r)))
        g = np.empty(k + 1)
        g[:k] = -(Fe.T @ (dh * 2.0 * s)) / n
        g[k] = -dnu.mean() * (nu - NU_LO)
        val = -ll.mean()
        if ridge > 0.0:          # pull towards PRIOR; the pull fades as the history grows (1 / n)
            d = w - PRIOR
            val += ridge / n * float(d @ d)
            g[:k] += 2.0 * ridge / n * d
        return val, g

    if start is not None:
        q0 = start
    else:          # the intraday model has a few more inputs than the daily one
        q0 = np.r_[_W0, np.full(k - _W0.size, 0.02), math.log(4.0)]
    res = minimize(obj, q0, jac=True, method="L-BFGS-B", bounds=[(0.0, 5.0)] * k + [(-6.0, 5.0)],
                   options={"maxiter": 80})
    q = np.asarray(res.x, dtype=np.float64)
    return {"w": q[:k].copy(), "nu": NU_LO + math.exp(q[k]), "floor": 1e-4 * v, "raw": q}


def scale(F: np.ndarray, g: dict) -> np.ndarray:
    return F @ g["w"] + g["floor"]


def multi_step(out: dict[int, np.ndarray], te: np.ndarray, sv2_grid: np.ndarray, e_past: np.ndarray, h_next: np.ndarray,
               nu: float, rho: float) -> None:
    """out[H][te] = sum of expected scale^2 over bars te+1 .. te+H, given bars up to te.

    The next bar's scale^2 (``h_next``) drifts back to a long-run level, keeping the share ``rho`` of the gap per bar.
    The long-run level is half the average over all past bars and half the average over the last 250 bars.
    ``e_past`` ends at bar te[-1] (deseasonalised moves); ``sv2_grid`` are the squared seasonal widths.
    """
    e2 = np.where(np.isfinite(e_past), e_past, 0.0) ** 2
    c = np.r_[0.0, np.cumsum(e2)]
    end = te - (te[-1] - (e2.size - 1))          # position of each te bar inside e_past
    start = np.maximum(end - 249, 0)
    mean_all = c[end + 1] / (end + 1)
    mean_late = (c[end + 1] - c[start]) / (end + 1 - start)
    level = 0.5 * (mean_all + mean_late) * max(nu - 2.0, 0.25) / nu      # from variance units to scale^2 units
    for H, arr in out.items():
        decay = rho ** np.arange(H, dtype=np.float64)
        for i, p in enumerate(te):
            ahead = sv2_grid[p + 1: p + 1 + H]
            if ahead.size < H:
                ahead = np.r_[ahead, np.ones(H - ahead.size)]
            arr[p] = float(np.sum(ahead * (level[i] + decay * (h_next[i] - level[i]))))

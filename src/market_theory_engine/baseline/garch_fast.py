"""Fast Numba analytical-gradient volatility models + exact closed-form multi-step paths.

Models (all compiled with exact single-pass forward sensitivities for L-BFGS-B):
  1. GARCH(1,1)-t         (plain; B1MG / B1MGL)
  2. Beta-t-GARCH (TGAS)  (score-driven Student-t; B1MT / B1MTL)
  3. B2C_ASYM             (two-component centered asymmetric Beta-t-GARCH; B2C / B2CL)
                          with optional causal exogenous variance innovation x_{t-1}
                          (e.g. standardized Parkinson range or log-volume surprise).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from .student_t import _GL_U, _GL_WT, c_nu_and_grad, digamma_njit


def _sig(x: float) -> float:
    if x >= 0.0:
        ex = math.exp(-x)
        return 1.0 / (1.0 + ex)
    ex = math.exp(x)
    return ex / (1.0 + ex)


# ---------------------------------------------------------------------------
# 0. IID Student-t (B0) & log-HAR-t (B1HAR0): value + exact analytical gradients
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def b0_t_negll_grad(e: np.ndarray, mu: float, h: float, nu: float) -> tuple[float, np.ndarray]:
    n = e.shape[0]
    c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    dc_dnu = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu) - 1.0 / nu)
    inv_h = 1.0 / h
    log_h = math.log(h)
    negll = 0.0
    g_mu = 0.0
    g_h = 0.0
    g_nu = 0.0
    for t in range(n):
        d = e[t] - mu
        r = d * d * inv_h
        den = nu + r
        negll -= c - 0.5 * log_h - 0.5 * (nu + 1.0) * math.log1p(r / nu)
        g_mu -= (nu + 1.0) * d * inv_h / den
        g_h -= 0.5 * inv_h * ((nu + 1.0) * r / den - 1.0)
        g_nu -= dc_dnu - 0.5 * math.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * den)
    grad = np.empty(3, dtype=np.float64)
    grad[0] = g_mu
    grad[1] = g_h
    grad[2] = g_nu
    return negll, grad


def fit_b0_t_fast(e: np.ndarray, start: np.ndarray | None = None) -> dict:
    """Fast analytical-gradient L-BFGS-B MLE for iid Student-t (B0)."""
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12
    nu_lo = 2.05

    def unpack(p):
        p1 = max(-15.0, min(15.0, float(p[1])))
        p2 = max(-12.0, min(6.0, float(p[2])))
        h = v * math.exp(p1)
        enu = math.exp(p2)
        nu = nu_lo + enu
        return float(p[0]), h, nu, enu

    def obj(p):
        mu, h, nu, enu = unpack(p)
        if nu > 250.0 or h <= 0.0:
            return 1e300, np.zeros(3, dtype=np.float64)
        nll, g = b0_t_negll_grad(e, mu, h, nu)
        if not math.isfinite(nll):
            return 1e300, np.zeros(3, dtype=np.float64)
        inv_n = 1.0 / max(1, e.shape[0])
        gp = np.array([g[0], g[1] * h, g[2] * enu], dtype=np.float64)
        return nll * inv_n, gp * inv_n

    if start is None:
        start = np.array([float(np.median(e)), 0.0, math.log(3.0)], dtype=np.float64)
    bounds = [(-10.0, 10.0), (-15.0, 15.0), (-10.0, 6.0)]
    res = minimize(obj, np.asarray(start, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 200})
    mu, h, nu, _ = unpack(res.x)
    if not math.isfinite(res.fun) or nu > 250.0 or h <= 0.0:
        mu, h, nu, _ = unpack(start)
        rx = np.asarray(start, dtype=np.float64)
    else:
        rx = np.asarray(res.x, dtype=np.float64)
    return {"mu": mu, "h": h, "nu": nu, "h0": v, "raw": rx,
            "negll": float(res.fun) * e.shape[0] if math.isfinite(res.fun) else 1e300}


@njit(cache=True, nogil=True)
def har_t_h(
    e: np.ndarray, mu: float, c0: float, c1: float, c2: float, c3: float, h0: float, eps: float
) -> np.ndarray:
    """Strictly causal HAR-t scale^2 path: log h_t = c0 + c1*log(rv1+eps) + c2*log(rv5+eps) + c3*log(rv22+eps)."""
    n = e.shape[0]
    out = np.empty(n, dtype=np.float64)
    lh_lo = math.log(max(1e-6 * h0, 1e-18))
    lh_hi = math.log(max(1e4 * h0, 1e-10))
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    for t in range(n):
        d = e[t] - mu
        cs[t + 1] = cs[t] + d * d
    for t in range(n):
        if t == 0:
            rv1 = h0
            rv5 = h0
            rv22 = h0
        else:
            rv1 = cs[t] - cs[t - 1]
            a5 = t - 5 if t > 5 else 0
            rv5 = (cs[t] - cs[a5]) / float(t - a5)
            a22 = t - 22 if t > 22 else 0
            rv22 = (cs[t] - cs[a22]) / float(t - a22)
        lh = c0 + c1 * math.log(rv1 + eps) + c2 * math.log(rv5 + eps) + c3 * math.log(rv22 + eps)
        if lh < lh_lo:
            lh = lh_lo
        elif lh > lh_hi:
            lh = lh_hi
        out[t] = math.exp(lh)
    return out


@njit(cache=True, nogil=True)
def har_t_negll_grad(
    e: np.ndarray, mu: float, c0: float, c1: float, c2: float, c3: float, nu: float, h0: float, eps: float
) -> tuple[float, np.ndarray]:
    """NegLL and exact analytical gradient w.r.t. [mu, c0, c1, c2, c3, nu]."""
    n = e.shape[0]
    c_ll = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    dc_ll = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu) - 1.0 / nu)
    lh_lo = math.log(max(1e-6 * h0, 1e-18))
    lh_hi = math.log(max(1e4 * h0, 1e-10))

    cs_d = np.empty(n + 1, dtype=np.float64)
    cs_d2 = np.empty(n + 1, dtype=np.float64)
    cs_d[0] = 0.0
    cs_d2[0] = 0.0
    for t in range(n):
        d = e[t] - mu
        cs_d[t + 1] = cs_d[t] + d
        cs_d2[t + 1] = cs_d2[t] + d * d

    negll = 0.0
    g_mu = 0.0
    g_c0 = 0.0
    g_c1 = 0.0
    g_c2 = 0.0
    g_c3 = 0.0
    g_nu = 0.0

    for t in range(n):
        if t == 0:
            l1 = math.log(h0 + eps)
            l5 = l1
            l22 = l1
            dlh_mu = 0.0
        else:
            rv1 = cs_d2[t] - cs_d2[t - 1]
            drv1 = -2.0 * (cs_d[t] - cs_d[t - 1])
            a5 = t - 5 if t > 5 else 0
            k5 = float(t - a5)
            rv5 = (cs_d2[t] - cs_d2[a5]) / k5
            drv5 = -2.0 * (cs_d[t] - cs_d[a5]) / k5
            a22 = t - 22 if t > 22 else 0
            k22 = float(t - a22)
            rv22 = (cs_d2[t] - cs_d2[a22]) / k22
            drv22 = -2.0 * (cs_d[t] - cs_d[a22]) / k22
            l1 = math.log(rv1 + eps)
            l5 = math.log(rv5 + eps)
            l22 = math.log(rv22 + eps)
            dlh_mu = c1 * drv1 / (rv1 + eps) + c2 * drv5 / (rv5 + eps) + c3 * drv22 / (rv22 + eps)

        lh = c0 + c1 * l1 + c2 * l5 + c3 * l22
        clipped = False
        if lh < lh_lo:
            lh = lh_lo
            clipped = True
        elif lh > lh_hi:
            lh = lh_hi
            clipped = True
        h = math.exp(lh)
        d = e[t] - mu
        inv_h = 1.0 / h
        r = d * d * inv_h
        den = nu + r
        negll -= c_ll - 0.5 * lh - 0.5 * (nu + 1.0) * math.log1p(r / nu)

        dl_mu_dir = (nu + 1.0) * d * inv_h / den
        # dL/d(log h) = h * dL/dh = 0.5 * ((nu+1)*r/den - 1)
        dl_lh = 0.5 * ((nu + 1.0) * r / den - 1.0)
        dl_nu_dir = dc_ll - 0.5 * math.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * den)

        if not clipped:
            g_mu -= dl_mu_dir + dl_lh * dlh_mu
            g_c0 -= dl_lh
            g_c1 -= dl_lh * l1
            g_c2 -= dl_lh * l5
            g_c3 -= dl_lh * l22
        else:
            g_mu -= dl_mu_dir
        g_nu -= dl_nu_dir

    grad = np.empty(6, dtype=np.float64)
    grad[0] = g_mu
    grad[1] = g_c0
    grad[2] = g_c1
    grad[3] = g_c2
    grad[4] = g_c3
    grad[5] = g_nu
    return negll, grad


def fit_har_t_fast(e: np.ndarray, start: np.ndarray | None = None) -> dict:
    """Fast analytical-gradient L-BFGS-B MLE for stationary causal log-HAR-t."""
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12
    eps = max(0.05 * v, 1e-12)
    lv = math.log(v + eps)
    nu_lo = 2.05

    def unpack(p):
        p1 = max(-10.0, min(10.0, float(p[1])))
        p2 = max(-10.0, min(10.0, float(p[2])))
        p3 = max(-8.0, min(8.0, float(p[3])))
        p4 = max(-8.0, min(8.0, float(p[4])))
        p5 = max(-12.0, min(6.0, float(p[5])))
        mu = float(p[0])
        # Total persistence S = 0.995 * sig(p2); weights via 3-way softmax on (0, p3, p4)
        sp2 = _sig(p2)
        S = 0.995 * sp2
        dS_p2 = 0.995 * sp2 * (1.0 - sp2)
        mx = max(0.0, p3, p4)
        ew1 = math.exp(0.0 - mx)
        ew2 = math.exp(p3 - mx)
        ew3 = math.exp(p4 - mx)
        wsum = ew1 + ew2 + ew3
        w1, w2, w3 = ew1 / wsum, ew2 / wsum, ew3 / wsum
        c1, c2, c3 = S * w1, S * w2, S * w3
        # Center c0 around (1 - S) * lv so p1=0 corresponds to unconditional scale
        c0 = (1.0 - S) * lv + p1
        enu = math.exp(p5)
        nu = nu_lo + enu
        return mu, c0, c1, c2, c3, nu, S, dS_p2, w1, w2, w3, enu

    def obj(p):
        mu, c0, c1, c2, c3, nu, S, dS_p2, w1, w2, w3, enu = unpack(p)
        if nu > 250.0:
            return 1e300, np.zeros(6, dtype=np.float64)
        nll, g = har_t_negll_grad(e, mu, c0, c1, c2, c3, nu, v, eps)
        if not math.isfinite(nll):
            return 1e300, np.zeros(6, dtype=np.float64)
        # Weak shrinkage on softmax logits to avoid degenerate single-lag collapse on tiny blocks
        reg = 0.05 * (p[3] * p[3] + p[4] * p[4])
        gp = np.empty(6, dtype=np.float64)
        gp[0] = g[0]
        gp[1] = g[1]
        gp[2] = (g[1] * (-lv) + g[2] * w1 + g[3] * w2 + g[4] * w3) * dS_p2
        gp[3] = S * w2 * (g[3] - (g[2] * w1 + g[3] * w2 + g[4] * w3)) + 0.10 * p[3]
        gp[4] = S * w3 * (g[4] - (g[2] * w1 + g[3] * w2 + g[4] * w3)) + 0.10 * p[4]
        gp[5] = g[5] * enu
        inv_n = 1.0 / max(1, e.shape[0])
        return (nll + reg) * inv_n, gp * inv_n

    if start is None:
        start = np.array([float(np.median(e)), -0.3, 1.0, 0.3, 0.5, math.log(3.5)], dtype=np.float64)
    bounds = [(-10.0, 10.0), (-8.0, 8.0), (-10.0, 10.0), (-8.0, 8.0), (-8.0, 8.0), (-10.0, 6.0)]
    res = minimize(obj, np.asarray(start, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250})
    mu, c0, c1, c2, c3, nu, *_ = unpack(res.x)
    if not math.isfinite(res.fun) or nu > 250.0:
        mu, c0, c1, c2, c3, nu, *_ = unpack(start)
        rx = np.asarray(start, dtype=np.float64)
    else:
        rx = np.asarray(res.x, dtype=np.float64)
    return {"mu": mu, "c0": c0, "c1": c1, "c2": c2, "c3": c3, "nu": nu, "h0": v, "eps": eps, "raw": rx,
            "negll": float(res.fun) * e.shape[0] if math.isfinite(res.fun) else 1e300}


def multi_step_har(
    vh: dict[int, np.ndarray],
    te: np.ndarray,
    w0: int,
    sv: np.ndarray,
    e_ext: np.ndarray,
    g: dict,
) -> None:
    """Strictly causal H-step expected scale^2 path for HAR-t conditioned on F_p (uses e_ext <= p)."""
    mu, c0, c1, c2, c3 = g["mu"], g["c0"], g["c1"], g["c2"], g["c3"]
    nu, h0, eps = g["nu"], g["h0"], g["eps"]
    ratio = nu / max(nu - 2.0, 0.25)
    lh_lo = math.log(max(1e-6 * h0, 1e-18))
    lh_hi = math.log(max(1e4 * h0, 1e-10))
    d2_all = (e_ext - mu) ** 2
    max_h = max(int(h) for h in vh)
    for t in te:
        pos = int(t - w0) + 1  # index of p+1 in e_ext (uses only d2_all[:pos] = F_p)
        buf_len = min(22, pos)
        buf = np.empty(22 + max_h, dtype=np.float64)
        start_b = 22 - buf_len
        if buf_len > 0:
            buf[start_b:22] = d2_all[pos - buf_len:pos]
        else:
            buf[:22] = h0
            start_b = 0
        h_steps = np.empty(max_h, dtype=np.float64)
        for m in range(max_h):
            end = 22 + m
            cnt = end - start_b
            rv1 = buf[end - 1] if cnt >= 1 else h0
            k5 = min(5, cnt)
            rv5 = float(np.mean(buf[end - k5:end])) if k5 > 0 else h0
            k22 = min(22, cnt)
            rv22 = float(np.mean(buf[end - k22:end])) if k22 > 0 else h0
            lh = c0 + c1 * math.log(rv1 + eps) + c2 * math.log(rv5 + eps) + c3 * math.log(rv22 + eps)
            lh = max(lh_lo, min(lh_hi, lh))
            hm = math.exp(lh)
            h_steps[m] = hm
            buf[end] = hm * ratio
        for Hh, out in vh.items():
            hi_sv = min(sv.size, int(t) + Hh + 1)
            a = sv[int(t) + 1:hi_sv] ** 2
            if a.size < Hh:
                pad = np.empty(Hh, dtype=np.float64)
                pad[:a.size] = a
                pad[a.size:] = a[-1] if a.size else 1.0
                a = pad
            out[int(t)] = float(np.dot(a, h_steps[:Hh]))


# ---------------------------------------------------------------------------
# 1. Plain GARCH(1,1)-t: value + exact analytical gradient
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def garch_t_negll_grad(
    e: np.ndarray, mu: float, omega: float, alpha: float, beta: float, nu: float, h0: float
) -> tuple[float, np.ndarray]:
    n = e.shape[0]
    c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    dc_dnu = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu) - 1.0 / nu)
    h_min = 1e-18

    h = h0
    dh_mu = 0.0
    dh_om = 0.0
    dh_al = 0.0
    dh_be = 0.0

    negll = 0.0
    g_mu = 0.0
    g_om = 0.0
    g_al = 0.0
    g_be = 0.0
    g_nu = 0.0

    for t in range(n):
        if t > 0:
            d_prev = e[t - 1] - mu
            d2 = d_prev * d_prev
            h_raw = omega + alpha * d2 + beta * h
            if h_raw > h_min:
                dh_mu = beta * dh_mu - 2.0 * alpha * d_prev
                dh_om = beta * dh_om + 1.0
                dh_al = beta * dh_al + d2
                dh_be = beta * dh_be + h
                h = h_raw
            else:
                h = h_min
                dh_mu = 0.0
                dh_om = 0.0
                dh_al = 0.0
                dh_be = 0.0

        d = e[t] - mu
        inv_h = 1.0 / h
        r = d * d * inv_h
        den = nu + r
        negll -= c - 0.5 * math.log(h) - 0.5 * (nu + 1.0) * math.log1p(r / nu)

        dl_mu_dir = (nu + 1.0) * d * inv_h / den
        dl_h = 0.5 * inv_h * ((nu + 1.0) * r / den - 1.0)
        dl_nu_dir = dc_dnu - 0.5 * math.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * den)

        g_mu -= dl_mu_dir + dl_h * dh_mu
        g_om -= dl_h * dh_om
        g_al -= dl_h * dh_al
        g_be -= dl_h * dh_be
        g_nu -= dl_nu_dir

    grad = np.empty(5, dtype=np.float64)
    grad[0] = g_mu
    grad[1] = g_om
    grad[2] = g_al
    grad[3] = g_be
    grad[4] = g_nu
    return negll, grad


def fit_garch_t_fast(e: np.ndarray, start: np.ndarray | None = None) -> dict:
    """Fast analytical-gradient L-BFGS-B MLE for plain GARCH(1,1)-t."""
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12
    nu_lo = 2.05
    nu_cap = math.exp(6.0)

    def unpack_and_jac(p):
        p1 = max(-25.0, min(25.0, float(p[1])))
        p2 = max(-25.0, min(25.0, float(p[2])))
        p3 = max(-15.0, min(15.0, float(p[3])))
        p4 = max(-12.0, min(6.0, float(p[4])))
        pers = _sig(p1)
        share = _sig(p2)
        dpers = pers * (1.0 - pers)
        dshare = share * (1.0 - share)
        alpha = pers * share
        beta = pers * (1.0 - share)
        ew = math.exp(p3)
        omega = v * (1.0 - pers) * ew
        enu = math.exp(p4)
        nu = nu_lo + enu
        return float(p[0]), omega, alpha, beta, nu, dpers, dshare, pers, share, ew, enu

    def obj(p):
        mu, om, al, be, nu, dpers, dshare, pers, share, ew, enu = unpack_and_jac(p)
        if nu > 250.0 or om <= 0.0:
            return 1e300, np.zeros(5, dtype=np.float64)
        nll, g = garch_t_negll_grad(e, mu, om, al, be, nu, v)
        if not math.isfinite(nll):
            return 1e300, np.zeros(5, dtype=np.float64)
        # Chain rule from (mu, omega, alpha, beta, nu) -> p
        gp = np.empty(5, dtype=np.float64)
        gp[0] = g[0]
        gp[1] = (g[1] * (-v * ew) + g[2] * share + g[3] * (1.0 - share)) * dpers
        gp[2] = (g[2] * pers - g[3] * pers) * dshare
        gp[3] = g[1] * om
        gp[4] = g[4] * enu
        # Normalize by n for well-conditioned L-BFGS-B line search
        inv_n = 1.0 / max(1, e.shape[0])
        return nll * inv_n, gp * inv_n

    if start is None:
        start = np.array([float(np.mean(e)), 2.5, -2.0, 0.0, math.log(3.0)], dtype=np.float64)
    bounds = [(-10.0, 10.0), (-12.0, 12.0), (-12.0, 12.0), (-10.0, 10.0), (-10.0, 6.0)]
    res = minimize(obj, np.asarray(start, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250})
    mu, om, al, be, nu, *_ = unpack_and_jac(res.x)
    if not math.isfinite(res.fun) or nu > nu_lo + nu_cap + 10.0 or om <= 0.0:
        mu, om, al, be, nu, *_ = unpack_and_jac(start)
        rx = np.asarray(start, dtype=np.float64)
    else:
        rx = np.asarray(res.x, dtype=np.float64)
    return {"mu": mu, "omega": om, "alpha": al, "beta": be, "nu": nu, "h0": v, "raw": rx,
            "negll": float(res.fun) * e.shape[0] if math.isfinite(res.fun) else 1e300}


# ---------------------------------------------------------------------------
# 2. Score-driven Beta-t-GARCH (TGAS): value + exact analytical gradient
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def tgas_negll_grad(
    e: np.ndarray, mu: float, omega: float, alpha: float, beta: float, nu: float, h0: float
) -> tuple[float, np.ndarray]:
    n = e.shape[0]
    c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    dc_dnu = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu) - 1.0 / nu)
    h_min = 1e-18

    h = h0
    dh_mu = 0.0
    dh_om = 0.0
    dh_al = 0.0
    dh_be = 0.0
    dh_nu = 0.0

    negll = 0.0
    g_mu = 0.0
    g_om = 0.0
    g_al = 0.0
    g_be = 0.0
    g_nu = 0.0

    for t in range(n):
        if t > 0:
            d_prev = e[t - 1] - mu
            d2 = d_prev * d_prev
            inv_hp = 1.0 / h
            u = d2 * inv_hp
            den_s = nu - 2.0 + u
            inv_den2 = 1.0 / (den_s * den_s)
            s_prev = (nu + 1.0) * d2 / den_s
            h_raw = omega + alpha * s_prev + beta * h
            if h_raw > h_min:
                ds_mu = -2.0 * d_prev * (nu + 1.0) * (nu - 2.0) * inv_den2
                ds_h = (nu + 1.0) * u * u * inv_den2
                ds_nu = d2 * (u - 3.0) * inv_den2
                mult = alpha * ds_h + beta

                dh_mu = mult * dh_mu + alpha * ds_mu
                dh_om = mult * dh_om + 1.0
                dh_al = mult * dh_al + s_prev
                dh_be = mult * dh_be + h
                dh_nu = mult * dh_nu + alpha * ds_nu
                h = h_raw
            else:
                h = h_min
                dh_mu = 0.0
                dh_om = 0.0
                dh_al = 0.0
                dh_be = 0.0
                dh_nu = 0.0

        d = e[t] - mu
        inv_h = 1.0 / h
        r = d * d * inv_h
        den = nu + r
        negll -= c - 0.5 * math.log(h) - 0.5 * (nu + 1.0) * math.log1p(r / nu)

        dl_mu_dir = (nu + 1.0) * d * inv_h / den
        dl_h = 0.5 * inv_h * ((nu + 1.0) * r / den - 1.0)
        dl_nu_dir = dc_dnu - 0.5 * math.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * den)

        g_mu -= dl_mu_dir + dl_h * dh_mu
        g_om -= dl_h * dh_om
        g_al -= dl_h * dh_al
        g_be -= dl_h * dh_be
        g_nu -= dl_nu_dir + dl_h * dh_nu

    grad = np.empty(5, dtype=np.float64)
    grad[0] = g_mu
    grad[1] = g_om
    grad[2] = g_al
    grad[3] = g_be
    grad[4] = g_nu
    return negll, grad


def fit_tgas_fast(e: np.ndarray, start: np.ndarray | None = None) -> dict:
    """Fast analytical-gradient L-BFGS-B MLE for Beta-t-GARCH (TGAS)."""
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12
    nu_lo = 2.5

    def unpack_and_jac(p):
        p1 = max(-25.0, min(25.0, float(p[1])))
        p2 = max(-25.0, min(25.0, float(p[2])))
        p3 = max(-15.0, min(15.0, float(p[3])))
        p4 = max(-12.0, min(6.0, float(p[4])))
        pers = _sig(p1)
        share = _sig(p2)
        dpers = pers * (1.0 - pers)
        dshare = share * (1.0 - share)
        alpha = pers * share
        beta = pers * (1.0 - share)
        ew = math.exp(p3)
        omega = v * (1.0 - pers) * ew
        enu = math.exp(p4)
        nu = nu_lo + enu
        return float(p[0]), omega, alpha, beta, nu, dpers, dshare, pers, share, ew, enu

    def obj(p):
        mu, om, al, be, nu, dpers, dshare, pers, share, ew, enu = unpack_and_jac(p)
        if nu > 250.0 or om <= 0.0:
            return 1e300, np.zeros(5, dtype=np.float64)
        nll, g = tgas_negll_grad(e, mu, om, al, be, nu, v)
        if not math.isfinite(nll):
            return 1e300, np.zeros(5, dtype=np.float64)
        gp = np.empty(5, dtype=np.float64)
        gp[0] = g[0]
        gp[1] = (g[1] * (-v * ew) + g[2] * share + g[3] * (1.0 - share)) * dpers
        gp[2] = (g[2] * pers - g[3] * pers) * dshare
        gp[3] = g[1] * om
        gp[4] = g[4] * enu
        inv_n = 1.0 / max(1, e.shape[0])
        return nll * inv_n, gp * inv_n

    if start is None:
        start = np.array([float(np.mean(e)), 2.5, -2.0, 0.0, math.log(3.0)], dtype=np.float64)
    bounds = [(-10.0, 10.0), (-12.0, 12.0), (-12.0, 12.0), (-10.0, 10.0), (-10.0, 6.0)]
    res = minimize(obj, np.asarray(start, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250})
    mu, om, al, be, nu, *_ = unpack_and_jac(res.x)
    if not math.isfinite(res.fun) or nu > 250.0 or om <= 0.0:
        mu, om, al, be, nu, *_ = unpack_and_jac(start)
        rx = np.asarray(start, dtype=np.float64)
    else:
        rx = np.asarray(res.x, dtype=np.float64)
    return {"mu": mu, "omega": om, "alpha": al, "beta": be, "nu": nu, "h0": v, "raw": rx,
            "negll": float(res.fun) * e.shape[0] if math.isfinite(res.fun) else 1e300}


# ---------------------------------------------------------------------------
# 3. B2C_ASYM: Two-component centered asymmetric Beta-t-GARCH
# ---------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def b2c_qs_h(
    e: np.ndarray,
    x_exo: np.ndarray,
    mu: float,
    omega_q: float,
    rho: float,
    phi: float,
    alpha_q: float,
    alpha_s: float,
    gamma_q: float,
    gamma_s: float,
    delta_x: float,
    nu: float,
    h0: float,
    gl_u: np.ndarray,
    gl_wt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward recursion returning (q, s, h) where h_t = max(q_t + s_t, h_min)."""
    n = e.shape[0]
    q_arr = np.empty(n, dtype=np.float64)
    s_arr = np.empty(n, dtype=np.float64)
    h_arr = np.empty(n, dtype=np.float64)
    c_nu, _ = c_nu_and_grad(nu, gl_u, gl_wt)
    h_min = 1e-4 * max(h0, 1e-12)
    has_x = x_exo.shape[0] == n

    q = omega_q if omega_q > h_min else h_min
    s = h0 - q
    h = q + s
    if h < h_min:
        h = h_min
    q_arr[0] = q
    s_arr[0] = s
    h_arr[0] = h

    for t in range(1, n):
        d = e[t - 1] - mu
        d2 = d * d
        u = d2 / h
        den = nu - 2.0 + u
        s_raw = (nu + 1.0) * d2 / den
        xi = s_raw - c_nu * h
        if d < 0.0:
            ell = 0.5 * s_raw
        elif d > 0.0:
            ell = -0.5 * s_raw
        else:
            ell = 0.0
        xv = x_exo[t - 1] if has_x else 0.0
        q_new = omega_q + rho * (q - omega_q) + alpha_q * xi + gamma_q * ell
        if q_new < h_min:
            q_new = h_min
        s_new = phi * s + alpha_s * xi + gamma_s * ell + delta_x * xv
        h_raw = q_new + s_new
        if h_raw < h_min:
            s_new = h_min - q_new
            h_raw = h_min
        q = q_new
        s = s_new
        h = h_raw
        q_arr[t] = q
        s_arr[t] = s
        h_arr[t] = h
    return q_arr, s_arr, h_arr


@njit(cache=True, nogil=True)
def b2c_negll_grad(
    e: np.ndarray,
    x_exo: np.ndarray,
    mu: float,
    omega_q: float,
    rho: float,
    phi: float,
    alpha_q: float,
    alpha_s: float,
    gamma_q: float,
    gamma_s: float,
    delta_x: float,
    nu: float,
    h0: float,
    gl_u: np.ndarray,
    gl_wt: np.ndarray,
    use_exo: bool,
) -> tuple[float, np.ndarray]:
    """NegLL and exact analytical gradient w.r.t. [mu, omega_q, rho, phi, alpha_q, alpha_s, gamma_q, gamma_s, delta_x, nu]."""
    n = e.shape[0]
    c_ll = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    dc_ll = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu) - 1.0 / nu)
    c_nu, dc_nu = c_nu_and_grad(nu, gl_u, gl_wt)
    h_min = 1e-4 * max(h0, 1e-12)

    # K = 10 parameters: 0:mu, 1:om_q, 2:rho, 3:phi, 4:aq, 5:as, 6:gq, 7:gs, 8:dx, 9:nu
    dq = np.zeros(10, dtype=np.float64)
    ds = np.zeros(10, dtype=np.float64)
    dh = np.zeros(10, dtype=np.float64)
    grad = np.zeros(10, dtype=np.float64)

    q = omega_q if omega_q > h_min else h_min
    if omega_q > h_min:
        dq[1] = 1.0
        ds[1] = -1.0
    s = h0 - q
    h = q + s
    if h < h_min:
        h = h_min
        dh[:] = 0.0

    negll = 0.0
    dxi = np.empty(10, dtype=np.float64)
    dell = np.empty(10, dtype=np.float64)
    dq_new = np.empty(10, dtype=np.float64)
    ds_new = np.empty(10, dtype=np.float64)

    for t in range(n):
        if t > 0:
            d = e[t - 1] - mu
            d2 = d * d
            u = d2 / h
            den = nu - 2.0 + u
            inv_den2 = 1.0 / (den * den)
            s_raw = (nu + 1.0) * d2 / den
            xi = s_raw - c_nu * h
            if d < 0.0:
                sgn_a = 0.5
            elif d > 0.0:
                sgn_a = -0.5
            else:
                sgn_a = 0.0
            ell = sgn_a * s_raw

            ds_mu = -2.0 * d * (nu + 1.0) * (nu - 2.0) * inv_den2
            ds_h = (nu + 1.0) * u * u * inv_den2
            ds_nu = d2 * (u - 3.0) * inv_den2

            dxi_dh = ds_h - c_nu
            dell_dh = sgn_a * ds_h

            for k in range(10):
                dxi[k] = dxi_dh * dh[k]
                dell[k] = dell_dh * dh[k]
            dxi[0] += ds_mu
            dxi[9] += ds_nu - dc_nu * h
            dell[0] += sgn_a * ds_mu
            dell[9] += sgn_a * ds_nu

            xv = x_exo[t - 1] if use_exo else 0.0
            q_raw = omega_q + rho * (q - omega_q) + alpha_q * xi + gamma_q * ell
            if q_raw > h_min:
                for k in range(10):
                    dq_new[k] = rho * dq[k] + alpha_q * dxi[k] + gamma_q * dell[k]
                dq_new[1] += 1.0 - rho
                dq_new[2] += q - omega_q
                dq_new[4] += xi
                dq_new[6] += ell
                q_next = q_raw
            else:
                for k in range(10):
                    dq_new[k] = 0.0
                q_next = h_min

            s_next = phi * s + alpha_s * xi + gamma_s * ell + delta_x * xv
            for k in range(10):
                ds_new[k] = phi * ds[k] + alpha_s * dxi[k] + gamma_s * dell[k]
            ds_new[3] += s
            ds_new[5] += xi
            ds_new[7] += ell
            if use_exo:
                ds_new[8] += xv

            h_raw = q_next + s_next
            if h_raw > h_min:
                for k in range(10):
                    dq[k] = dq_new[k]
                    ds[k] = ds_new[k]
                    dh[k] = dq_new[k] + ds_new[k]
                q = q_next
                s = s_next
                h = h_raw
            else:
                for k in range(10):
                    dq[k] = dq_new[k]
                    ds[k] = -dq_new[k]
                    dh[k] = 0.0
                q = q_next
                s = h_min - q_next
                h = h_min

        d = e[t] - mu
        inv_h = 1.0 / h
        r = d * d * inv_h
        den = nu + r
        negll -= c_ll - 0.5 * math.log(h) - 0.5 * (nu + 1.0) * math.log1p(r / nu)

        dl_mu_dir = (nu + 1.0) * d * inv_h / den
        dl_h = 0.5 * inv_h * ((nu + 1.0) * r / den - 1.0)
        dl_nu_dir = dc_ll - 0.5 * math.log1p(r / nu) + 0.5 * (nu + 1.0) * r / (nu * den)

        for k in range(10):
            grad[k] -= dl_h * dh[k]
        grad[0] -= dl_mu_dir
        grad[9] -= dl_nu_dir

    return negll, grad


def fit_b2c_fast(
    e: np.ndarray,
    x_exo: np.ndarray | None = None,
    start: np.ndarray | None = None,
) -> dict:
    """Fast analytical-gradient L-BFGS-B MLE for B2C_ASYM (two-component asymmetric Beta-t-GARCH).

    Nested sigmoid parameterization prevents label-switching:
      phi = 0.05 + 0.90 * sig(p3)                 in (0.05, 0.95)
      rho = (phi + 0.02) + (0.9995 - phi - 0.02) * sig(p2)   in (phi + 0.02, 0.9995)
    """
    e = np.ascontiguousarray(e, dtype=np.float64)
    use_exo = x_exo is not None and x_exo.shape[0] == e.shape[0] and bool(np.any(x_exo != 0.0))
    xv = np.ascontiguousarray(x_exo, dtype=np.float64) if use_exo else np.zeros(0, dtype=np.float64)
    v = float(np.var(e)) + 1e-12
    nu_lo = 2.5
    rho_hi = 0.9995

    def unpack(p):
        p1 = max(-8.0, min(8.0, float(p[1])))
        p2 = max(-10.0, min(10.0, float(p[2])))
        p3 = max(-10.0, min(10.0, float(p[3])))
        p4 = max(-12.0, min(3.0, float(p[4])))
        p5 = max(-12.0, min(3.0, float(p[5])))
        p6 = max(-6.0, min(6.0, float(p[6])))
        p7 = max(-6.0, min(6.0, float(p[7])))
        p8 = max(-8.0, min(8.0, float(p[8])))
        p9 = max(-10.0, min(6.0, float(p[9])))

        mu = float(p[0])
        ew = math.exp(p1)
        omega_q = v * ew
        sp3 = _sig(p3)
        phi = 0.05 + 0.90 * sp3
        dphi_p3 = 0.90 * sp3 * (1.0 - sp3)
        sp2 = _sig(p2)
        span = rho_hi - (phi + 0.02)
        rho = (phi + 0.02) + span * sp2
        drho_p2 = span * sp2 * (1.0 - sp2)
        drho_p3 = (1.0 - sp2) * dphi_p3

        aq = 0.35 * _sig(p4)
        daq = aq * (1.0 - _sig(p4))
        a_s = 0.35 * _sig(p5)
        das = a_s * (1.0 - _sig(p5))
        # Asymmetric leverage constrained smoothly to (-0.15, 0.25)
        sg6 = _sig(p6)
        gq = -0.15 + 0.40 * sg6
        dgq = 0.40 * sg6 * (1.0 - sg6)
        sg7 = _sig(p7)
        gs = -0.15 + 0.40 * sg7
        dgs = 0.40 * sg7 * (1.0 - sg7)
        # Optional exogenous variance innovation (e.g. Parkinson range or volume surprise)
        if use_exo:
            sg8 = _sig(p8)
            dx = 0.50 * v * sg8
            ddx = 0.50 * v * sg8 * (1.0 - sg8)
        else:
            dx = 0.0
            ddx = 0.0
        enu = math.exp(p9)
        nu = nu_lo + enu
        return (mu, omega_q, rho, phi, aq, a_s, gq, gs, dx, nu,
                drho_p2, drho_p3, dphi_p3, daq, das, dgq, dgs, ddx, enu)

    def obj(p):
        (mu, om_q, rho, phi, aq, a_s, gq, gs, dx, nu,
         drho_p2, drho_p3, dphi_p3, daq, das, dgq, dgs, ddx, enu) = unpack(p)
        if nu > 250.0 or om_q <= 0.0:
            return 1e300, np.zeros(10, dtype=np.float64)
        nll, g = b2c_negll_grad(e, xv, mu, om_q, rho, phi, aq, a_s, gq, gs, dx, nu, v, _GL_U, _GL_WT, use_exo)
        if not math.isfinite(nll):
            return 1e300, np.zeros(10, dtype=np.float64)
        # Small weak regularizer toward stable component weights (prevents runaway on tiny blocks)
        reg = 0.5 * (p[4] + 3.0) ** 2 * 0.01 + 0.5 * (p[5] + 2.5) ** 2 * 0.01 + 0.5 * p[6] ** 2 * 0.05 + 0.5 * p[7] ** 2 * 0.05
        dreg = np.zeros(10, dtype=np.float64)
        dreg[4] = 0.01 * (p[4] + 3.0)
        dreg[5] = 0.01 * (p[5] + 2.5)
        dreg[6] = 0.05 * p[6]
        dreg[7] = 0.05 * p[7]
        gp = np.empty(10, dtype=np.float64)
        gp[0] = g[0]
        gp[1] = g[1] * om_q
        gp[2] = g[2] * drho_p2
        gp[3] = g[2] * drho_p3 + g[3] * dphi_p3
        gp[4] = g[4] * daq
        gp[5] = g[5] * das
        gp[6] = g[6] * dgq
        gp[7] = g[7] * dgs
        gp[8] = g[8] * ddx if use_exo else 0.0
        gp[9] = g[9] * enu
        inv_n = 1.0 / max(1, e.shape[0])
        return (nll + reg) * inv_n, (gp + dreg) * inv_n

    if start is None:
        # Sensible financial-series defaults: slow rho ~0.99, fast phi ~0.82, gentle leverage
        start = np.array([
            float(np.mean(e)), 0.0, 3.0, 1.8, -2.5, -2.0, -0.5, -0.5, -2.0, math.log(3.0),
        ], dtype=np.float64)
    bounds = [
        (-10.0, 10.0), (-6.0, 6.0), (-10.0, 10.0), (-10.0, 10.0),
        (-12.0, 3.0), (-12.0, 3.0), (-6.0, 6.0), (-6.0, 6.0),
        (-8.0, 8.0) if use_exo else (-2.0, -2.0), (-10.0, 6.0),
    ]
    res = minimize(obj, np.asarray(start, dtype=np.float64), method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 250})
    (mu, om_q, rho, phi, aq, a_s, gq, gs, dx, nu, *_) = unpack(res.x)
    if not math.isfinite(res.fun) or nu > 250.0 or om_q <= 0.0:
        (mu, om_q, rho, phi, aq, a_s, gq, gs, dx, nu, *_) = unpack(start)
        rx = np.asarray(start, dtype=np.float64)
    else:
        rx = np.asarray(res.x, dtype=np.float64)
    return {
        "mu": mu, "omega_q": om_q, "rho": rho, "phi": phi,
        "alpha_q": aq, "alpha_s": a_s, "gamma_q": gq, "gamma_s": gs,
        "delta_x": dx, "nu": nu, "h0": v, "raw": rx, "use_exo": use_exo,
        "negll": float(res.fun) * e.shape[0] if math.isfinite(res.fun) else 1e300,
    }


def multi_step_b2c(
    vh: dict[int, np.ndarray],
    te: np.ndarray,
    sv: np.ndarray,
    q_next: np.ndarray,
    s_next: np.ndarray,
    g: dict,
) -> None:
    """Exact closed-form E[sum_{m=1..H} sv_{p+m}^2 E[h_{p+m} | F_p]] given (q_{p+1}, s_{p+1}) | F_p."""
    om_q, rho, phi = g["omega_q"], g["rho"], g["phi"]
    i0 = int(te[0])
    j = te - i0
    dq = q_next - om_q
    for Hh, out in vh.items():
        end_idx = min(sv.size, int(te[-1]) + Hh + 1)
        a = sv[i0:end_idx] ** 2
        if a.size < int(te[-1]) - i0 + Hh + 1:
            pad = np.empty(int(te[-1]) - i0 + Hh + 1, dtype=np.float64)
            pad[:a.size] = a
            pad[a.size:] = a[-1] if a.size else 1.0
            a = pad
        ks = np.arange(0, Hh, dtype=np.float64)
        s_one = _wsum(a, np.ones(Hh, dtype=np.float64))[j]
        s_rho = _wsum(a, rho ** ks)[j]
        s_phi = _wsum(a, phi ** ks)[j]
        out[te] = om_q * s_one + s_rho * dq + s_phi * s_next


def _wsum(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """out[i] = sum_{k=1..len(w)} a[i+k] * w[k-1] (0 beyond the end), vectorized via correlate."""
    n = a.size
    H = w.size
    if n == 0 or H == 0:
        return np.zeros(n, dtype=np.float64)
    pad = np.concatenate([a, np.zeros(H, dtype=np.float64)])
    return np.correlate(pad[1:], w, mode="valid")[:n]

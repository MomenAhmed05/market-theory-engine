"""Numba-compiled Student-t helpers, digamma, and Gauss-Legendre score-centering constants."""
from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.special import gammaln

LN2 = math.log(2.0)

# Precompute 40-point Gauss-Legendre nodes/weights on [0, 1] once at import time.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(40)
_GL_U = np.ascontiguousarray(0.5 * (_GL_X + 1.0), dtype=np.float64)
_GL_WT = np.ascontiguousarray(0.5 * _GL_W, dtype=np.float64)


@njit(cache=True, nogil=True)
def digamma_njit(x: float) -> float:
    """Accurate digamma psi(x) for x > 0 (max abs error < 1e-13)."""
    r = 0.0
    while x < 8.0:
        r -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    r += math.log(x) - 0.5 * inv
    r -= inv2 * (
        1.0 / 12.0
        - inv2 * (
            1.0 / 120.0
            - inv2 * (
                1.0 / 252.0
                - inv2 * (1.0 / 240.0 - inv2 * (1.0 / 132.0))
            )
        )
    )
    return r


@njit(cache=True, nogil=True)
def c_nu_and_grad(nu: float, gl_u: np.ndarray, gl_wt: np.ndarray) -> tuple[float, float]:
    """Exact centering constant c(nu) = E[(nu+1) Z^2 / (nu - 2 + Z^2)] for Z ~ t_nu and dc/dnu.

    Change of variables z = sqrt(nu) tan(theta) maps z in [0, inf) to theta in [0, pi/2],
    so pdf(z) dz = 2 C(nu) sqrt(nu) cos^(nu-1)(theta) dtheta, and
    g(theta, nu) = (nu+1) nu sin^2(theta) / (nu - 2 cos^2(theta)).
    For large nu, truncate smoothly at theta_max = min(pi/2, 9 / sqrt(nu)) so all quadrature
    points sit on the active mass of cos^(nu-1)(theta).
    """
    half_pi = 0.5 * math.pi
    t_max = 9.0 / math.sqrt(nu)
    if t_max > half_pi:
        t_max = half_pi
    log_norm = math.log(2.0) + math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(math.pi)
    dlog_norm = 0.5 * (digamma_njit(0.5 * (nu + 1.0)) - digamma_njit(0.5 * nu))
    norm = math.exp(log_norm)

    val = 0.0
    dval = 0.0
    m = gl_u.shape[0]
    for i in range(m):
        th = t_max * gl_u[i]
        wt = t_max * gl_wt[i]
        ct = math.cos(th)
        st = math.sin(th)
        if ct <= 1e-15:
            continue
        log_ct = math.log(ct)
        p = norm * math.exp((nu - 1.0) * log_ct)
        dp = p * (dlog_norm + log_ct)
        c2 = ct * ct
        s2 = st * st
        denom = nu - 2.0 * c2
        num = (nu + 1.0) * nu * s2
        g = num / denom
        dg = ((2.0 * nu + 1.0) * s2 * denom - num) / (denom * denom)
        val += wt * p * g
        dval += wt * (dp * g + p * dg)
    return val, dval


def c_nu(nu: float) -> float:
    """Python wrapper returning c(nu)."""
    return float(c_nu_and_grad(float(nu), _GL_U, _GL_WT)[0])


def t_logpdf_bits(z, nu):
    """Vectorized standard Student-t log density in BITS (unit scale)."""
    z = np.asarray(z, dtype=np.float64)
    nu = np.asarray(nu, dtype=np.float64)
    ln = (
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * np.log(nu * np.pi)
        - 0.5 * (nu + 1.0) * np.log1p(z * z / nu)
    )
    return ln / LN2


@njit(cache=True, nogil=True)
def garch_h(e: np.ndarray, mu: float, omega: float, alpha: float, beta: float, h0: float) -> np.ndarray:
    """GARCH(1,1) conditional scale-squared recursion."""
    n = e.shape[0]
    h = np.empty(n, dtype=np.float64)
    h[0] = h0
    for t in range(1, n):
        d = e[t - 1] - mu
        v = omega + alpha * d * d + beta * h[t - 1]
        h[t] = v if v > 1e-18 else 1e-18
    return h


@njit(cache=True, nogil=True)
def tgas_h(e: np.ndarray, mu: float, omega: float, alpha: float, beta: float, nu: float, h0: float) -> np.ndarray:
    """Score-driven Student-t (Beta-t-GARCH) conditional scale-squared recursion."""
    n = e.shape[0]
    h = np.empty(n, dtype=np.float64)
    h[0] = h0
    for t in range(1, n):
        d = e[t - 1] - mu
        hp = h[t - 1]
        w = (nu + 1.0) / (nu - 2.0 + d * d / hp)
        v = omega + alpha * w * d * d + beta * hp
        h[t] = v if v > 1e-18 else 1e-18
    return h

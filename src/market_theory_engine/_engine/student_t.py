"""Student-t utilities (natural-log internals, bits at the API edge) and GARCH(1,1) recursion."""
import math

import numpy as np
from numba import njit
from scipy.special import gammaln

LN2 = math.log(2.0)


@njit(cache=True)
def garch_h(e, mu, omega, alpha, beta, h0):
    """GARCH(1,1) conditional variance for a residual series e - mu (h[0] = h0)."""
    n = e.shape[0]
    h = np.empty(n)
    h[0] = h0
    for t in range(1, n):
        d = e[t - 1] - mu
        h[t] = omega + alpha * d * d + beta * h[t - 1]
    return h


@njit(cache=True)
def _garch_t_negll(e, mu, omega, alpha, beta, nu, h0):
    n = e.shape[0]
    c = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
    h = h0
    s = 0.0
    for t in range(n):
        if t > 0:
            d = e[t - 1] - mu
            h = omega + alpha * d * d + beta * h
        z = (e[t] - mu) / math.sqrt(h)
        s += c - 0.5 * math.log(h) - (nu + 1.0) / 2.0 * math.log1p(z * z / nu)
    return -s


def t_logpdf_bits(z, nu):
    """Vectorised standard-t log density in BITS (unit scale)."""
    z = np.asarray(z, float)
    nu = np.asarray(nu, float)
    ln = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - (nu + 1) / 2 * np.log1p(z * z / nu)
    return ln / LN2

"""Scorers: prequential log score (bits/bar vs B0), CRPS, QLIKE, Wilson bounds.

Conventions (BENCHMARK-PLAN.md sec 3.5, tasks D/E/F):
- Log score uses the Student-t predictive density, in bits (log base 2).
- bits_vs_b0 = mean(model ll - B0 ll) over scored bars (B0 = unconditional
  Student-t refit at each block start on past bars only).
- CRPS by sampling (fixed seed, deterministic): works for t and quantile heads.
- QLIKE(rv, fv) = rv/fv - log(rv/fv) - 1, with tiny floor for stability.
"""
from math import log, pi

import numpy as np
import pandas as pd
from scipy.special import gammaln

LN2 = log(2.0)


def t_logpdf_bits(y, loc, scale, nu):
    """Student-t log density in bits. All args broadcastable arrays/scalars."""
    y = np.asarray(y, dtype=float)
    loc = np.asarray(loc, dtype=float)
    scale = np.asarray(scale, dtype=float)
    nu = np.asarray(nu, dtype=float)
    scale = np.maximum(scale, 1e-12)
    nu = np.maximum(nu, 2.01)
    z = (y - loc) / scale
    ll = (gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0)
          - 0.5 * np.log(nu * pi) - np.log(scale)
          - (nu + 1.0) / 2.0 * np.log1p(z * z / nu))
    return ll / LN2


def fit_student_t(x):
    """Fast unconditional Student-t MLE (B0 building block).

    loc = median, scale from MAD, dof by coarse grid on the profile likelihood.
    Returns (loc, scale, dof). NaN-safe.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return 0.0, 1.0, 5.0
    loc = float(np.median(x))
    mad = float(np.median(np.abs(x - loc)))
    scale = mad * 1.4826 if mad > 0 else float(np.std(x)) if float(np.std(x)) > 0 else 1.0
    best_nu, best_ll = 5.0, -np.inf
    for nu in (3.0, 4.0, 5.0, 8.0, 12.0, 30.0):
        ll = float(np.sum(t_logpdf_bits(x, loc, scale, nu)))
        if ll > best_ll:
            best_ll, best_nu = ll, nu
    return loc, scale, best_nu


def prequential_b0(df: pd.DataFrame, col: str = "ret_f"):
    """Unconditional Student-t refit at each monthly block start (past only).

    Returns ll_b0 in bits aligned to df.index (NaN where unscored).
    """
    ll = np.full(len(df), np.nan)
    blocks = sorted(df["block"].unique().tolist())
    for b in blocks[1:]:
        past = pd.DataFrame(df.loc[df["block"] < b])
        test = pd.DataFrame(df.loc[df["block"] == b])
        if len(past) < 1440 or len(test) == 0:
            continue
        loc, scale, nu = fit_student_t(past[col].to_numpy(dtype=float))
        ll[test.index.to_numpy()] = t_logpdf_bits(
            test[col].to_numpy(dtype=float), loc, scale, nu)
    return ll


def qlike(rv, fv, floor: float = 1e-12):
    """QLIKE for volatility forecasts. Lower is better."""
    rv = np.maximum(np.asarray(rv, dtype=float), floor)
    fv = np.maximum(np.asarray(fv, dtype=float), floor)
    q = rv / fv - np.log(rv / fv) - 1.0
    m = np.isfinite(q)
    if int(np.sum(m)) == 0:
        return float("nan"), 0
    return float(np.mean(q[m])), int(np.sum(m))

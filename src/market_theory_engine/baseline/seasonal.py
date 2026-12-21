"""Empirical-Bayes harmonic-shrunk seasonality for scale (ToD x day-type) and flow mean."""
from __future__ import annotations

import numpy as np

NBIN = 288


def daytype(dow: np.ndarray) -> np.ndarray:
    """0 = Mon-Fri, 1 = Sat, 2 = Sun."""
    return np.where(dow == 5, 1, np.where(dow == 6, 2, 0)).astype(np.int64)


def seasonal(
    eps: np.ndarray,
    bins: np.ndarray,
    shrink: bool = True,
    harmonics: int = 6,
) -> np.ndarray:
    """Time-of-day scale profile: mean |eps| per 5-minute bin (count-weighted mean 1).

    For daily or single-bin streams (<= 2 occupied bins), returns flat ones to avoid
    spurious noise estimation across degenerate bins.
    """
    a = np.abs(eps)
    cnts = np.bincount(bins, minlength=NBIN)
    occ = int(np.sum(cnts > 0))
    if occ <= 2:
        return np.ones(NBIN, dtype=np.float64)
    sums = np.bincount(bins, weights=a, minlength=NBIN)
    sq = np.bincount(bins, weights=a * a, minlength=NBIN)
    s = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    mean_s = float(np.nanmean(s))
    if not np.isfinite(mean_s) or mean_s <= 0:
        return np.ones(NBIN, dtype=np.float64)
    s = np.where(np.isfinite(s), s, mean_s)
    multi = np.flatnonzero(cnts > 1)
    if shrink and cnts.sum() > 10 * occ and multi.size >= 2:
        used = np.flatnonzero(cnts > 0)
        k = used * (2.0 * np.pi / NBIN)
        h_max = min(int(harmonics), max(1, (used.size - 1) // 4))
        X = np.column_stack(
            [np.ones(used.size)]
            + [fn(h * k) for h in range(1, h_max + 1) for fn in (np.cos, np.sin)]
        )
        w = cnts[used].astype(np.float64)
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], s[used] * sw, rcond=None)[0]
        sm_used = X @ beta
        within = (sq[multi] - cnts[multi] * s[multi] * s[multi]) / np.maximum(cnts[multi] - 1, 1)
        dof_sum = float(np.sum(cnts[multi] - 1))
        pooled = max(0.0, float(np.sum(within * (cnts[multi] - 1)) / max(dof_sum, 1.0)))
        noise = pooled / w
        tau2 = max(0.0, float(np.sum(w * ((s[used] - sm_used) ** 2 - noise)) / np.sum(w)))
        lam = tau2 / np.maximum(tau2 + noise, 1e-30)
        s_shrunk = np.maximum(sm_used + lam * (s[used] - sm_used), 0.15 * mean_s)
        s = s.copy()
        s[used] = s_shrunk
        # Unoccupied bins take the mean of occupied shrunk bins
        s[cnts == 0] = float(np.mean(s_shrunk))
    s = np.maximum(s, 0.15 * mean_s)
    denom = float(np.sum(s * cnts) / max(float(cnts.sum()), 1.0))
    return s / max(denom, 1e-12)


def seasonal_w(
    eps: np.ndarray,
    bins: np.ndarray,
    dt: np.ndarray,
    shrink: bool = True,
    harmonics: int = 6,
) -> np.ndarray:
    """Separable (3, 288) day-type x ToD scale table.

    On daily streams (<= 2 occupied ToD bins), collapses to flat ToD x day-type (weekday/Sat/Sun).
    """
    s_tod = seasonal(eps, bins, shrink=shrink, harmonics=harmonics)
    a = np.abs(eps) / s_tod[bins]
    cnt = np.bincount(dt, minlength=3)
    d = np.where(cnt > 0, np.bincount(dt, weights=a, minlength=3) / np.maximum(cnt, 1), np.nan)
    d = np.where(np.isfinite(d), d, 1.0)
    # Guard tiny Saturday/Sunday samples (prevent extreme day-type multipliers from < 25 bars)
    if np.any((cnt > 0) & (cnt < 25)):
        d = np.where((cnt > 0) & (cnt < 25), (cnt * d + 25.0 * 1.0) / (cnt + 25.0), d)
    # Prevent identically-zero day-type multipliers (e.g. flat weekend/holiday bars)
    d = np.maximum(d, 0.15)
    denom = float(np.sum(d * cnt) / max(float(cnt.sum()), 1.0))
    d = d / max(denom, 1e-12)
    return d[:, None] * s_tod[None, :]


def seasonal_mean_eb(
    vals: np.ndarray,
    bins: np.ndarray,
    harmonics: int = 6,
) -> np.ndarray:
    """Empirical-Bayes harmonic-shrunk ToD mean profile (used for flow background seasonality).

    Absorbs recurring intraday order-flow tilts (e.g. session-open flow patterns) cleanly
    without leaking raw bin noise into forecasts or clock discovery.
    """
    cnts = np.bincount(bins, minlength=NBIN)
    occ = int(np.sum(cnts > 0))
    multi = np.flatnonzero(cnts > 1)
    if occ <= 2 or cnts.sum() < 10 * occ or multi.size < 2:
        return np.zeros(NBIN, dtype=np.float64)
    used = np.flatnonzero(cnts > 0)
    sums = np.bincount(bins, weights=vals, minlength=NBIN)
    sq = np.bincount(bins, weights=vals * vals, minlength=NBIN)
    m = np.where(cnts > 0, sums / np.maximum(cnts, 1), 0.0)
    gmean = float(np.sum(sums) / max(float(cnts.sum()), 1.0))
    w = cnts[used].astype(np.float64)
    within = (sq[multi] - cnts[multi] * m[multi] * m[multi]) / np.maximum(cnts[multi] - 1, 1)
    dof_sum = float(np.sum(cnts[multi] - 1))
    pooled = max(0.0, float(np.sum(within * (cnts[multi] - 1)) / max(dof_sum, 1.0)))
    noise = pooled / w
    # Shrink toward smooth harmonic curve + global mean
    k = used * (2.0 * np.pi / NBIN)
    h_max = min(int(harmonics), max(1, (used.size - 1) // 4))
    X = np.column_stack(
        [np.ones(used.size)]
        + [fn(h * k) for h in range(1, h_max + 1) for fn in (np.cos, np.sin)]
    )
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X * sw[:, None], m[used] * sw, rcond=None)[0]
    sm_used = X @ beta
    # Shrink the harmonic fit itself toward global mean if total variance < sampling noise
    tau2_raw = max(0.0, float(np.sum(w * ((m[used] - gmean) ** 2 - noise)) / np.sum(w)))
    if tau2_raw <= 0.0:
        return np.full(NBIN, gmean, dtype=np.float64)
    tau2_res = max(0.0, float(np.sum(w * ((m[used] - sm_used) ** 2 - noise)) / np.sum(w)))
    lam = tau2_res / np.maximum(tau2_res + noise, 1e-30)
    out = np.full(NBIN, gmean, dtype=np.float64)
    out[used] = sm_used + lam * (m[used] - sm_used)
    return out

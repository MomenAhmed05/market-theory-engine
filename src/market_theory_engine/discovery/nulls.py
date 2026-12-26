"""Zero-global calibrated null runners, safe shift samplers, and week-shift diagnostics."""
from __future__ import annotations

from functools import partial
from threading import Lock
import math
from typing import Callable

import numpy as np

from ..parallel import n_cores, run_all


def n_max(alpha_family: float, mult: int = 4) -> int:
    return int(math.ceil(float(mult) / max(float(alpha_family), 1e-12)))


def k_allowed(alpha_family: float, n: int) -> int:
    return int(math.floor(float(alpha_family) * (int(n) + 1) - 1.0 + 1e-12))


def p_value(k: int, n: int) -> float:
    return (1.0 + float(k)) / (1.0 + float(n))


def _gpd_fit(nulls: np.ndarray | list[float], frac: float = 0.1) -> tuple[float, float, float] | None:
    """Fit GPD (location 0) to exceedances above the (1 - frac) quantile; None if degenerate."""
    from scipy.stats import genpareto
    x = np.sort(np.asarray(nulls, dtype=np.float64))
    if x.size < 20:
        return None
    u = float(np.quantile(x, 1.0 - frac))
    exc = x[x > u] - u
    if exc.size < 10 or float(np.ptp(exc)) <= 0.0:
        return None
    c, _, scale = genpareto.fit(exc, floc=0.0)
    if not (math.isfinite(float(c)) and math.isfinite(float(scale)) and float(scale) > 0.0):
        return None
    return u, float(c), float(scale)


def gpd_tau(nulls: np.ndarray | list[float], alpha_family: float, frac: float = 0.1) -> float:
    from scipy.stats import genpareto
    if alpha_family >= frac:
        return float("inf")
    fit = _gpd_fit(nulls, frac=frac)
    if fit is None:
        return float("inf")
    u, c, scale = fit
    return float(u + genpareto.isf(alpha_family / frac, c, loc=0.0, scale=scale))


def gpd_p(nulls: np.ndarray | list[float], obs: float, frac: float = 0.1) -> float:
    from scipy.stats import genpareto
    x = np.sort(np.asarray(nulls, dtype=np.float64))
    m = x.size
    if not math.isfinite(obs) or m == 0:
        return 1.0
    u = float(np.quantile(x, 1.0 - frac))
    if obs <= u:
        return (1.0 + float(np.sum(x >= obs))) / (1.0 + m)
    fit = _gpd_fit(x, frac=frac)
    if fit is None:
        return (1.0 + float(np.sum(x >= obs))) / (1.0 + m)
    u, c, scale = fit
    return float(frac * genpareto.sf(obs - u, c, loc=0.0, scale=scale))


class InOrder:
    """Random numbers for copy 0, 1, 2 ... always drawn in this order. Copies are made on several cores, and a copy that asks for
    its number too early would otherwise get the number of another one."""

    def __init__(self, draw: Callable[[], object]) -> None:
        self._draw, self._got, self._lock = draw, [], Lock()

    def __call__(self, j: int):
        with self._lock:
            while len(self._got) <= j:
                self._got.append(self._draw())
            return self._got[j]


def _ahead(draw: Callable[[int], dict[str, float]], first: int, total: int) -> Callable[[int], dict[str, float]]:
    """Draw some copies ahead on several cores. The caller still reads them one by one in the same order and stops at the same
    copy, so the result is the same; copies after the stop are thrown away."""
    n = n_cores()
    if n <= 1:
        return draw
    kept: dict[int, dict[str, float]] = {}

    def get(j: int) -> dict[str, float]:
        if j not in kept:
            kept.clear()
            m = min(4 * n, (first if j < first else total) - j)          # never past the planned number of copies
            kept.update(zip(range(j, j + m), run_all([partial(draw, i) for i in range(j, j + m)])))
        return kept[j]

    return get


def run_sequential(
    obs: dict[str, float],
    draw: Callable[[int], dict[str, float]],
    alpha_family: float,
    n: int | None = None,
    mult: int = 4,
    tail_gpd: dict | None = None,
    need_positive: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, int], int, int, dict[str, dict]]:
    """Zero-global Besag-Clifford sequential null runner with optional GPD tail and exact fallback."""
    n_full = int(n) if n is not None else n_max(alpha_family, mult=mult)
    K = k_allowed(alpha_family, n_full)
    n_run = min(n_full, int(tail_gpd["n0"])) if tail_gpd is not None else n_full
    draw = _ahead(draw, n_run, n_full)
    vals: dict[str, list[float]] = {f: [] for f in obs}
    k = {f: (K + 1 if need_positive and not (obs[f] > 0.0) else 0) for f in obs}
    drawn = 0
    while drawn < n_run and not all(k[f] > K for f in obs):
        d = draw(drawn)
        drawn += 1
        for f in obs:
            v = float(d[f])
            vals[f].append(v)
            if k[f] <= K and v >= obs[f]:
                k[f] += 1
    unstable: set[str] = set()
    if tail_gpd is not None and n_run < n_full:
        frac = float(tail_gpd["frac"])
        # Stability check depends purely on null draws (never obs), preserving exact Type-I control.
        for f in obs:
            if k[f] <= K:
                fit = _gpd_fit(vals[f], frac=frac)
                if fit is None or fit[1] > 0.30:
                    unstable.add(f)
        if unstable:
            while drawn < n_full and not all(k[f] > K for f in unstable):
                d = draw(drawn)
                drawn += 1
                for f in unstable:
                    v = float(d[f])
                    vals[f].append(v)
                    if k[f] <= K and v >= obs[f]:
                        k[f] += 1
    tau: dict[str, float] = {}
    decisions: dict[str, dict] = {}
    for f in obs:
        if tail_gpd is not None and n_run < n_full and f not in unstable:
            if k[f] > K:
                tau[f], p = float("inf"), None
            else:
                frac = float(tail_gpd["frac"])
                p = gpd_p(vals[f], obs[f], frac)
                tau[f] = gpd_tau(vals[f], alpha_family, frac)
            decisions[f] = {"mode": "gpd", "n0": n_run, "drawn": drawn, "k": k[f], "p_tail": p, "accept_p": tau[f] < float("inf")}
        else:
            mode = "full_fallback" if f in unstable else "full"
            if k[f] > K or len(vals[f]) <= K:
                tau[f] = float("inf")
            else:
                tau[f] = float(np.sort(np.asarray(vals[f], dtype=np.float64))[::-1][K])
            decisions[f] = {"mode": mode, "n": n_full, "drawn": drawn, "k": k[f], "p": p_value(k[f], n_full)}
    return {f: np.asarray(v, dtype=np.float64) for f, v in vals.items()}, tau, k, drawn, n_full, decisions


def sample_non_day_shifts(
    rng: np.random.Generator,
    n_bars: int,
    day_bars: int = 288,
    guard_bars: int = 12,
    count: int = 1,
) -> np.ndarray:
    """Safely sample circular shifts NOT within ``guard_bars`` of a multiple of ``day_bars``.

    Precomputes the exact valid integer set so short/holiday blocks (e.g. ``n_bars == 2 * day_bars``)
    NEVER enter an infinite rejection-sampling loop on short holiday-length blocks.
    """
    n = int(n_bars)
    d = max(1, int(day_bars))
    g = max(0, int(guard_bars))
    cnt = max(0, int(count))
    if cnt == 0 or n <= 2:
        return np.zeros(0, dtype=np.int64)
    lo = d if n > 2 * d else 1
    hi = n - d if n > 2 * d else n - 1
    if lo >= hi:
        lo, hi = 1, max(2, n - 1)
    cands = np.arange(lo, hi, dtype=np.int64)
    rem = cands % d
    dist = np.minimum(rem, d - rem)
    valid = cands[dist > g]
    if valid.size == 0:
        # Relax guard first (e.g., exactly 2-day holiday block -> half-day shift = day_bars // 2)
        valid = cands[dist > 0]
    if valid.size == 0:
        # Ultimate short-block rule: half-block shift (never 0)
        half = max(1, n // 2)
        return np.full(cnt, half, dtype=np.int64)
    return rng.choice(valid, size=cnt, replace=True).astype(np.int64)


def rotate_within_day(
    z: np.ndarray,
    scored: np.ndarray,
    bars_per_day: int,
    rot: tuple[int, int],
    min_day: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circularly rotate scored residuals within each complete day (preserves daily dependence)."""
    z2 = np.array(z, dtype=np.float64, copy=True)
    bpd = int(bars_per_day)
    lo, hi = int(rot[0]), int(rot[1])
    if bpd <= 1:
        return z2
    for d in range(z.size // bpd):
        s0 = d * bpd
        idx = np.flatnonzero(scored[s0 : s0 + bpd]) + s0
        nd = idx.size
        if nd < max(min_day, lo + hi + 1):
            continue
        sh = int(rng.integers(lo, nd - hi + 1))
        z2[idx] = np.roll(z[idx], sh)
    return z2


def shift_whole_days(
    arr: np.ndarray,
    day_bars: int,
    min_days: int,
    max_days: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Whole-day circular shift preserving intraday time-of-day alignment."""
    n = arr.size
    nd = max(1, n // max(1, int(day_bars)))
    lo = max(1, min(int(min_days), nd - 1))
    hi = max(lo + 1, min(int(max_days) + 1, nd))
    sh_d = int(rng.integers(lo, hi))
    return np.roll(arr, sh_d * int(day_bars))


def whole_week_shift_check(
    eval_shift_fn: Callable[[int], float],
    obs_gain: float,
    bars_per_week: int = 2016,
    weeks: tuple[int, ...] = (1, 2, -1),
) -> dict:
    """Diagnostic check: does a clock effect survive shifting by exact whole weeks?"""
    shifted = {}
    for w in weeks:
        try:
            shifted[int(w)] = float(eval_shift_fn(int(w) * int(bars_per_week)))
        except Exception:
            shifted[int(w)] = float("nan")
    finite = [v for v in shifted.values() if math.isfinite(v)]
    max_shift = max(finite) if finite else float("nan")
    persists = bool(math.isfinite(max_shift) and obs_gain > 0 and max_shift >= 0.75 * obs_gain)
    return {"obs_gain": float(obs_gain), "shifted_gains": shifted, "max_week_shift": max_shift, "week_linked_flag": persists}

"""Panel-level hidden forced-unwind detector.

Exact Bayesian marginal likelihood ratio for a hidden multi-day seller vs a single-hour generic
shock, with strictly point-in-time cross-sectional residualization, optional Winsorization to
reduce false alarms during ordinary repricing, offline window scanning, and causal online scoring.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TAUS = np.array([0.003, 0.01, 0.03, 0.1], dtype=np.float64)
LEVELS = np.array([0.0, 0.5, 1.0], dtype=np.float64)
LN2 = math.log(2.0)
DEFAULT_REVERSION_THRESHOLD = 1.35  # chosen on practice panels for at most 8% false calls on news that stays (1.4.1)
_VWAP6 = np.array([1.6, 1.0, 0.7, 0.7, 1.0, 1.6], dtype=np.float64)
_REV_GRID = tuple(
    (rho, hl, ker)
    for rho in (0.3, 0.45, 0.6, 0.8)
    for hl in (4.0, 8.0, 15.0, 30.0)
    for ker in ("exp", "power")
)

_SHAPE_CACHE: dict[tuple[int, ...], np.ndarray] = {}
_REV_BASIS_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_AVG_BASIS_CACHE: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
FAINT_BITS = -6.0        # with the news filter on, a push may be this faint, but each bit below 0 asks for one more bit of return
AVERAGE_WEIGHT = 0.25   # chosen on practice panels (1.4.1)


def _flow_profile(n_days: int, rho: float, hl: float, kernel: str, vwap: bool, T: int, hpd: int) -> np.ndarray:
    q = np.zeros(T, dtype=np.float64)
    span = min(T, hpd * n_days)
    if vwap and hpd == 6:
        pat = np.tile(_VWAP6 / _VWAP6.mean(), n_days)
        q[:span] = pat[:span]
    else:
        q[:span] = 1.0
    tau = np.arange(T, dtype=np.float64)
    if kernel == "exp":
        kap = (1.0 - rho) + rho * np.power(2.0, -tau / hl)
    else:
        kap = (1.0 - rho) + rho * np.power(1.0 + tau / hl, -0.5)
    dkap = kap - np.r_[0.0, kap[:-1]]
    return np.convolve(q, dkap)[:T]


def _reversion_basis(T: int, n_max_eff: int, hpd: int) -> tuple[np.ndarray, np.ndarray]:
    key = (int(T), int(n_max_eff), int(hpd))
    if key not in _REV_BASIS_CACHE:
        rep_rows, unw_rows = [], []
        vw_opts = (False, True) if hpd == 6 else (False,)
        for n_ in range(1, max(1, int(n_max_eff)) + 1):
            for vw in vw_opts:
                g0 = _flow_profile(n_, 0.0, 4.0, "exp", vw, T, hpd)
                n0 = float(np.linalg.norm(g0))
                if n0 > 1e-12:
                    rep_rows.append(g0 / n0)
                for rho, hl, ker in _REV_GRID:
                    g1 = _flow_profile(n_, rho, hl, ker, vw, T, hpd)
                    n1 = float(np.linalg.norm(g1))
                    if n1 > 1e-12:
                        unw_rows.append(g1 / n1)
        _REV_BASIS_CACHE[key] = (
            np.asarray(rep_rows, dtype=np.float64),
            np.asarray(unw_rows, dtype=np.float64),
        )
    return _REV_BASIS_CACHE[key]


def reversion_score(
    Z: np.ndarray,
    start_h: int,
    win_len: int,
    now: int | None = None,
    history: np.ndarray | None = None,
    max_days: int = 4,
    hours_per_day: int = 6,
) -> float | None:
    """LOO-direction shape log-likelihood ratio (bits): rebounding unwind (rho > 0) vs permanent repricing (rho = 0).

    Projects each hour of ``Z[start_h : start_h + T]`` onto the window's residual holdings direction
    using leave-one-out inside the window to eliminate own-noise bias, then compares best partial-reversion
    impact profile against permanent flow with zero rebound.
    """
    arr = np.asarray(Z, dtype=np.float64)
    Z2 = arr.reshape(-1, arr.shape[-1])
    hpd = int(hours_per_day)
    end_h = Z2.shape[0] if now is None else min(int(now), Z2.shape[0])
    s0 = int(start_h)
    L = int(win_len)
    T = min(48, end_h - s0)
    if s0 < 0 or L < 2 or T < max(8, hpd):
        return None
    n_max_eff = min(int(max_days), T // hpd)
    if n_max_eff < 1:
        return None
    Z0 = np.where(np.isfinite(Z2), Z2, 0.0)
    b = Z0[s0 : s0 + L].sum(axis=0)
    bn = float(np.linalg.norm(b))
    if bn <= 1e-12:
        return None
    nb = b / bn
    x = Z0[s0 : s0 + T] @ nb
    for k in range(min(L, T)):
        bk = b - Z0[s0 + k]
        bkn = float(np.linalg.norm(bk))
        if bkn > 1e-12:
            x[k] = float(Z0[s0 + k] @ (bk / bkn))
    if history is not None:
        H2 = np.asarray(history, dtype=np.float64).reshape(-1, Z2.shape[1])
        H0 = np.where(np.isfinite(H2), H2, 0.0)
        s2 = max(float(np.var(H0 @ nb)), 1e-12)
    else:
        s2 = 1.0
    u_rep, u_unw = _reversion_basis(T, n_max_eff, hpd)
    p_rep = float(np.max(np.maximum(0.0, u_rep @ x) ** 2))
    p_unw = float(np.max(np.maximum(0.0, u_unw @ x) ** 2))
    return float((p_unw - p_rep) / (2.0 * s2 * LN2))


def _average_basis(T: int, pre: int, win: int, hpd: int) -> tuple[np.ndarray, np.ndarray]:
    """Many possible courses of a push on ``T`` hours, around a window of ``win`` days that starts at hour ``pre``: (stays, comes back)."""
    key = (int(T), int(pre), int(win), int(hpd))
    if key not in _AVG_BASIS_CACHE:
        stays, back = [], []
        for ds in (-1, 0, 1):
            s = pre + ds * hpd
            if s < 0 or s >= T:
                continue
            for n in range(max(1, win - 1), win + 3):
                h = n * hpd
                flows = [np.ones(h), np.linspace(2.0, 0.0, h, endpoint=False) + 1.0 / h]
                if hpd == 6:
                    flows.append(np.tile(_VWAP6 / _VWAP6.mean(), n))
                for k, f in enumerate(flows):
                    q = np.zeros(T)
                    m = min(T - s, h)
                    q[s : s + m] = f[:m]
                    stays.append(q)
                    tau = np.arange(T, dtype=np.float64)
                    for rho in (0.2, 0.35, 0.5, 0.65, 0.8):
                        for hl in (4.0, 8.0, 15.0, 30.0):
                            for ker in ("exp", "power") if k < 2 else ("exp",):
                                kap = (1.0 - rho) + rho * (np.power(2.0, -tau / hl) if ker == "exp" else np.power(1.0 + tau / hl, -0.5))
                                back.append(np.convolve(q, kap - np.r_[0.0, kap[:-1]])[:T])
        _AVG_BASIS_CACHE[key] = (np.array(stays), np.array(back))
    return _AVG_BASIS_CACHE[key]


def _average_bits(Zc: np.ndarray, start_h: int, win_len: int, hpd: int) -> float:
    """Evidence in bits that a push comes back, averaged over all courses and sizes, from every market at once."""
    a, e = max(0, start_h - hpd), min(Zc.shape[0], start_h + 8 * hpd)
    X = Zc[a:e]

    def evidence(G):
        g = (G ** 2).sum(axis=1)
        S = ((G @ X) ** 2).sum(axis=1)
        d = 1.0 + TAUS[:, None] * g
        L = -0.5 * X.shape[1] * np.log(d) + TAUS[:, None] * S / (2.0 * d)
        top = float(L.max())
        return top + math.log(float(np.mean(np.exp(L - top))))

    stays, back = _average_basis(e - a, start_h - a, max(1, win_len // hpd), hpd)
    return (evidence(back) - evidence(stays)) / LN2


def window_reversion_max(
    Z: np.ndarray,
    start_h: int,
    win_len: int,
    now: int | None = None,
    history: np.ndarray | None = None,
    max_days: int = 4,
    hours_per_day: int = 6,
) -> float | None:
    """How clearly a push comes back (bits): the best score over start lookbacks {0, 1, 2} days, plus a part of the averaged evidence for a return.

    Each market is centred on the hours before the push. Without this, a file that was centred on its whole length
    makes news look like a push that comes back, because the push itself is a part of the average.
    """
    hpd = int(hours_per_day)
    arr = np.asarray(Z, dtype=np.float64)
    Z2 = arr.reshape(-1, arr.shape[-1])
    end = Z2.shape[0] if now is None else min(int(now), Z2.shape[0])
    Z0 = np.where(np.isfinite(Z2[:end]), Z2[:end], 0.0)
    before = Z0[: max(0, int(start_h) - 2 * hpd)]
    if history is not None:
        H2 = np.asarray(history, dtype=np.float64).reshape(-1, Z2.shape[1])
        before = np.concatenate([np.where(np.isfinite(H2), H2, 0.0), before])
    size = 1.0
    if before.shape[0] >= 10 * hpd:
        mean = before.mean(axis=0)
        Z0, before = Z0 - mean, before - mean
        size = max(float(np.sqrt(np.mean(before.var(axis=0)))), 1e-6)
    else:
        before = None
    scs = []
    for d in (0, hpd, 2 * hpd):
        a = max(0, int(start_h) - d)
        L = int(win_len) + min(d, int(start_h))
        sc = reversion_score(Z0, a, L, now=end, history=before, max_days=max_days, hours_per_day=hpd)
        if sc is not None:
            scs.append(sc)
    if not scs:
        return None
    return float(max(scs) + AVERAGE_WEIGHT * max(0.0, _average_bits(Z0 / size, int(start_h), int(win_len), hpd)))


def shapes(n: int) -> np.ndarray:
    """All day-level schedules in {0, 0.5, 1}^n with at least one positive day."""
    key = (int(n),)
    if key not in _SHAPE_CACHE:
        g = np.array(np.meshgrid(*[LEVELS] * int(n), indexing="ij"), dtype=np.float64).reshape(int(n), -1).T
        _SHAPE_CACHE[key] = g[g.max(axis=1) > 0.0]
    return _SHAPE_CACHE[key]


def window_gain(
    Z: np.ndarray,
    n_days: int,
    n_starts: int,
    hours_per_day: int = 6,
) -> dict:
    """Exact Bayesian UNWIND vs GENERIC SHOCK gain (bits) on a (hours_per_day * n_days, N) panel."""
    Z0 = np.where(np.isfinite(Z), np.asarray(Z, dtype=np.float64), 0.0)
    hrs = Z0.shape[0]
    hpd = int(hours_per_day)
    Y = Z0.reshape(int(n_days), hpd, -1).sum(axis=1)
    L_window = math.log2(5.0 * max(int(n_starts), 1))
    sh = shapes(int(n_days))
    V = sh @ Y
    S = (sh ** 2).sum(axis=1) * float(hpd)
    best_u = (-np.inf, None, None)
    for tau2 in TAUS:
        lr = (-0.5 * np.log1p(tau2 * S))[:, None] + tau2 * (V ** 2) / (2.0 * (1.0 + tau2 * S))[:, None]
        tot = lr.sum(axis=1) / LN2 - int(n_days) * math.log2(3.0) - math.log2(len(TAUS)) - L_window
        k = int(np.argmax(tot))
        if tot[k] > best_u[0]:
            best_u = (float(tot[k]), sh[k].tolist(), float(tau2))
    best_s = (-np.inf, None, None)
    for tau2 in TAUS:
        lr = -0.5 * math.log1p(tau2) + tau2 * (Z0 ** 2) / (2.0 * (1.0 + tau2))
        tot = lr.sum(axis=1) / LN2 - math.log2(max(hrs, 1)) - math.log2(len(TAUS)) - L_window
        k = int(np.argmax(tot))
        if tot[k] > best_s[0]:
            best_s = (float(tot[k]), k, float(tau2))
    return {
        "unwind_bits": best_u[0],
        "unwind_schedule": best_u[1],
        "unwind_tau2": best_u[2],
        "shock_bits": best_s[0],
        "shock_hour": best_s[1],
        "shock_tau2": best_s[2],
        "unwind_minus_shock": best_u[0] - best_s[0],
    }


def holdings(
    Z: np.ndarray,
    schedule: list[float] | np.ndarray,
    tau2: float,
    hours_per_day: int = 6,
) -> np.ndarray:
    """Posterior mean hidden-seller holdings vector w_i given window residuals and schedule."""
    Z0 = np.where(np.isfinite(Z), np.asarray(Z, dtype=np.float64), 0.0)
    s = np.repeat(np.asarray(schedule, dtype=np.float64), int(hours_per_day))
    S = float(s @ s)
    return float(tau2) * (s @ Z0) / (1.0 + float(tau2) * S)


def residualize_panel(
    ret_panel: np.ndarray | pd.DataFrame,
    hours_per_day: int = 6,
    min_history_days: int = 20,
    z_clip: float | None = 6.0,
) -> np.ndarray:
    """Strictly point-in-time cross-sectional residualizer.

    Accepts ``(n_days, hours_per_day, N)``, ``(n_bars, N)``, or DataFrame ``(n_bars, N)``.
    At each bar, subtracts the cross-sectional mean return across valid assets; at each day ``d``,
    standardizes each asset using strictly past days ``0 .. d-1`` (returns NaN during warm-up).
    Optional ``z_clip`` winsorizes single-bar jump outliers to suppress ordinary-repricing false alarms.
    """
    arr = ret_panel.to_numpy(dtype=np.float64) if isinstance(ret_panel, pd.DataFrame) else np.asarray(ret_panel, dtype=np.float64)
    hpd = int(hours_per_day)
    if arr.ndim == 2:
        nd = arr.shape[0] // hpd
        if nd == 0:
            return np.zeros((0, hpd, arr.shape[1]), dtype=np.float64)
        R = arr[: nd * hpd].reshape(nd, hpd, arr.shape[1])
    elif arr.ndim == 3:
        R = arr
        nd, hpd = R.shape[0], R.shape[1]
    else:
        raise ValueError(f"expected 2D or 3D panel, got shape {arr.shape}")

    n_assets = R.shape[2]
    # Remove cross-sectional market mean per bar (strictly contemporaneous within bar)
    with np.errstate(invalid="ignore"):
        mkt = np.nanmean(R, axis=2, keepdims=True)
    E = R - mkt
    Zh = np.full_like(E, np.nan, dtype=np.float64)

    # Accumulate strictly past-only sums & squared sums per asset day-by-day
    sum_x = np.zeros(n_assets, dtype=np.float64)
    sum_x2 = np.zeros(n_assets, dtype=np.float64)
    cnt = np.zeros(n_assets, dtype=np.float64)
    min_obs = max(12, int(min_history_days) * hpd // 2)

    for d in range(nd):
        if d >= int(min_history_days):
            ok_a = cnt >= min_obs
            with np.errstate(invalid="ignore", divide="ignore"):
                mu = np.where(ok_a, sum_x / np.maximum(cnt, 1.0), np.nan)
                var = np.where(ok_a, sum_x2 / np.maximum(cnt, 1.0) - mu * mu, np.nan)
                sd = np.where(ok_a & (var > 0.0), np.sqrt(np.maximum(var, 1e-24)), np.nan)
            z_d = (E[d] - mu[None, :]) / sd[None, :]
            if z_clip is not None:
                c = float(z_clip)
                z_d = np.where(np.isfinite(z_d), np.clip(z_d, -c, c), np.nan)
            Zh[d] = z_d
        # Update history AFTER scoring day d (strictly causal)
        ed = E[d]
        fin = np.isfinite(ed)
        sum_x += np.where(fin, ed, 0.0).sum(axis=0)
        sum_x2 += np.where(fin, ed * ed, 0.0).sum(axis=0)
        cnt += fin.sum(axis=0)
    return Zh


def scan_panel(
    panel: np.ndarray | pd.DataFrame,
    max_days: int = 5,
    hours_per_day: int = 6,
    already_standardized: bool = True,
    min_history_days: int = 20,
    z_clip: float | None = 6.0,
    threshold_bits: float | None = None,
    min_unwind_minus_shock: float = 0.0,
    reversion_filter: bool = False,
    reversion_threshold: float = DEFAULT_REVERSION_THRESHOLD,
    history_panel: np.ndarray | None = None,
) -> dict:
    """Blind window scan across 1..``max_days`` for hidden forced-unwind episodes.

    Always computes the LOO-direction ``reversion_bits`` (rebounding unwind vs permanent repricing)
    for every candidate window's best detection. When ``reversion_filter=True``, also requires
    ``reversion_bits > reversion_threshold`` (suppressing permanent-repricing false alarms).
    """
    if threshold_bits is None:
        threshold_bits = FAINT_BITS if reversion_filter else 0.0
    if int(hours_per_day) < 1 or int(max_days) < 1:
        raise ValueError("hours per day and max days must be 1 or more")
    look = np.asarray(panel, dtype=np.float64)
    if look.ndim not in (2, 3):
        raise ValueError(f"the panel needs rows (hours) and columns (markets); this one has {look.ndim} dimension{'s' if look.ndim != 1 else ''}")
    if not np.isfinite(look).any():
        raise ValueError("the panel has no numbers")
    if look.ndim == 2 and look.shape[0] < int(hours_per_day):
        raise ValueError(f"the panel has {look.shape[0]} rows, less than one day of {int(hours_per_day)} hours")
    if already_standardized:
        Zh = np.asarray(panel, dtype=np.float64)
        if Zh.ndim == 2:
            nd = Zh.shape[0] // int(hours_per_day)
            Zh = Zh[: nd * int(hours_per_day)].reshape(nd, int(hours_per_day), Zh.shape[1])
        if z_clip is not None:
            Zh = np.where(np.isfinite(Zh), np.clip(Zh, -float(z_clip), float(z_clip)), np.nan)
        hist_use = history_panel
    else:
        Zh = residualize_panel(panel, hours_per_day=hours_per_day, min_history_days=min_history_days, z_clip=z_clip)
        hist_use = history_panel

    if not np.isfinite(Zh).any():
        raise ValueError(
            f"too little history: raw returns need more than {int(min_history_days)} days before the first check, here are {Zh.shape[0]}"
        )
    nd, hpd, n_assets = Zh.shape
    Z2 = Zh.reshape(nd * hpd, n_assets)
    # A mean that was estimated on a short past leaves a slow drift in every market, which looks like a push. Centre on all hours.
    every = Z2 if hist_use is None else np.concatenate([np.asarray(hist_use, dtype=np.float64).reshape(-1, n_assets), Z2])
    if every.shape[0] >= 30 * hpd:
        seen = np.isfinite(every)
        Zh = Zh - np.where(seen, every, 0.0).sum(axis=0) / np.maximum(seen.sum(axis=0), 1)
    windows = []
    for n in range(1, min(int(max_days), nd) + 1):
        n_starts = nd - n + 1
        for d0 in range(n_starts):
            r = window_gain(Zh[d0 : d0 + n].reshape(hpd * n, n_assets), n, n_starts, hours_per_day=hpd)
            r["d0"] = int(d0)
            r["n_days"] = int(n)
            r["detected"] = bool(r["unwind_bits"] > threshold_bits and r["unwind_minus_shock"] > min_unwind_minus_shock)
            windows.append(r)

    # Non-overlapping detections sorted by excess over generic shock
    flagged = sorted(
        [w for w in windows if w["detected"]],
        key=lambda w: -(w["unwind_minus_shock"]),
    )
    detections = []
    occupied: set[int] = set()
    for w in flagged:
        days = set(range(w["d0"], w["d0"] + w["n_days"]))
        if days & occupied:
            continue
        occupied |= days        # before the filter: a rejected window must not come back as a weaker part of itself
        rev = window_reversion_max(
            Z2, w["d0"] * hpd, w["n_days"] * hpd,
            now=nd * hpd, history=hist_use, max_days=min(4, int(max_days)), hours_per_day=hpd,
        )
        faint = max(0.0, -w["unwind_bits"])                          # a push above 0 bits asks for nothing more
        if reversion_filter and (rev is None or rev <= float(reversion_threshold) + faint):
            continue
        Z_sub = Zh[w["d0"] : w["d0"] + w["n_days"]].reshape(hpd * w["n_days"], n_assets)
        hw = holdings(Z_sub, w["unwind_schedule"], w["unwind_tau2"], hours_per_day=hpd)
        detections.append({**w, "reversion_bits": rev, "holdings": hw})

    best = max(windows, key=lambda w: w["unwind_minus_shock"]) if windows else None
    if best is not None and not detections:
        rev_b = window_reversion_max(
            Z2, best["d0"] * hpd, best["n_days"] * hpd,
            now=nd * hpd, history=hist_use, max_days=min(4, int(max_days)), hours_per_day=hpd,
        )
        Z_sub = Zh[best["d0"] : best["d0"] + best["n_days"]].reshape(hpd * best["n_days"], n_assets)
        best = {**best, "reversion_bits": rev_b, "holdings": holdings(Z_sub, best["unwind_schedule"], best["unwind_tau2"], hours_per_day=hpd)}
    elif detections:
        best = detections[0]

    return {
        "n_days": int(nd),
        "n_assets": int(n_assets),
        "hours_per_day": int(hpd),
        "reversion_filter": bool(reversion_filter),
        "reversion_threshold": float(reversion_threshold),
        "detected": bool(detections),
        "detections": detections,
        "best": best,
        "windows": windows,
    }


def online_unwind_score(
    Zh: np.ndarray,
    max_days: int = 5,
    hours_per_day: int = 6,
    z_clip: float | None = 6.0,
) -> pd.DataFrame:
    """Strictly causal hour-by-hour forced-unwind score (uses trailing data <= t only)."""
    arr = np.asarray(Zh, dtype=np.float64)
    hpd = int(hours_per_day)
    if arr.ndim == 3:
        Z2 = arr.reshape(-1, arr.shape[2])
    else:
        Z2 = arr
    if z_clip is not None:
        Z2 = np.where(np.isfinite(Z2), np.clip(Z2, -float(z_clip), float(z_clip)), np.nan)
    n_bars, n_assets = Z2.shape
    rows = []
    for t in range(hpd - 1, n_bars):
        best_u = -np.inf
        best_m = -np.inf
        best_n = 1
        max_n = min(int(max_days), (t + 1) // hpd)
        for n in range(1, max_n + 1):
            len_b = n * hpd
            sub = Z2[t + 1 - len_b : t + 1]
            r = window_gain(sub, n, 1, hours_per_day=hpd)
            if r["unwind_minus_shock"] > best_m:
                best_m = r["unwind_minus_shock"]
                best_u = r["unwind_bits"]
                best_n = n
        rows.append({"bar": int(t), "unwind_bits": float(best_u), "unwind_minus_shock": float(best_m), "n_days": int(best_n)})
    return pd.DataFrame(rows)

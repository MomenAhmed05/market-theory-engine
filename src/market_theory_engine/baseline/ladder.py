"""Prequential baseline ladder (zero globals, cached regressions, analytical gradients, asymmetric volatility).

Supports:
  - B1MT / B1MTL   : score-driven Beta-t-GARCH (UTC/NY/LON zones)
  - B1MG / B1MGL   : plain GARCH(1,1)-t (UTC/NY/LON zones)
  - B2C  / B2CL    : two-component centered asymmetric Beta-t-GARCH (UTC/NY/LON zones)
                     with optional causal Parkinson range (when OHLC exists)
  - Flow-factor EB harmonic-shrunk ToD mean (MDL-selectable, absorbs intraday flow tilts)
  - Daily-bar aware warm-up & ToD bypass (no longer throws away the first 288 trading days!)
  - Strictly causal moment-matched variance (raw / eb_winsor / ewma / model)
  - Gibbs-Candes Adaptive Conformal Inference (ACI) online multi-step interval scaling
"""
from __future__ import annotations

import math
from functools import partial

import numpy as np
import pandas as pd

from ..config import EngineConfig
from ..parallel import n_cores, one_blas_thread, run_all
from ..stream import MarketStream
from . import garch_fast, hx, intraday, seasonal, student_t

FLOW_WIN = (12, 48, 288, 2016)
RET_WIN = (48, 288)
RET_WIN_LONG = (48, 288, 864, 2016)
CLIP_SD = 8.0
HUBER_K = 1.345
HX_DAY_PRIOR = 50.0


def _lag(a: np.ndarray, k: int) -> np.ndarray:
    if k >= a.size:
        return np.full(a.size, np.nan, dtype=np.float64)
    return np.concatenate([np.full(k, np.nan, dtype=np.float64), a[:-k]])


def past_means(x: np.ndarray, wins: tuple[int, ...]) -> np.ndarray:
    """Mean of x over bars t-w .. t-1 for each w (invalid bars skipped; 0 where none)."""
    v = np.isfinite(x)
    x0 = np.where(v, x, 0.0)
    cs = np.r_[0.0, np.cumsum(x0)]
    cn = np.r_[0.0, np.cumsum(v.astype(np.float64))]
    n = x.size
    t = np.arange(n)
    out = np.empty((n, len(wins)), dtype=np.float64)
    for j, w in enumerate(wins):
        a = np.maximum(t - w, 0)
        s = cs[t] - cs[a]
        c = cn[t] - cn[a]
        out[:, j] = np.where(c > 0.0, s / np.maximum(c, 1.0), 0.0)
    return out


def _huber(D: np.ndarray, y: np.ndarray, iters: int = 4) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    for _ in range(iters):
        r = y - D @ coef
        med = float(np.median(r))
        sc = 1.4826 * float(np.median(np.abs(r - med))) + 1e-12
        a = np.abs(r) / (HUBER_K * sc)
        w = np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12))
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)
    return coef


def _huber_ridge(D: np.ndarray, y: np.ndarray, lam: float, iters: int = 4) -> np.ndarray:
    """Huber IRLS with ridge penalty ``lam`` on non-intercept columns (column 0 unpenalized)."""
    k = D.shape[1]
    if k <= 1 or lam <= 0.0:
        return _huber(D, y, iters=iters)
    Df = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)
    yf = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    sq_lam = math.sqrt(float(lam))
    reg_D = np.zeros((k - 1, k), dtype=np.float64)
    reg_D[np.arange(k - 1), np.arange(1, k)] = sq_lam
    reg_y = np.zeros(k - 1, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(np.vstack([Df, reg_D]), np.r_[yf, reg_y], rcond=None)
    for _ in range(iters):
        r = yf - Df @ coef
        med = float(np.median(r))
        sc = 1.4826 * float(np.median(np.abs(r - med))) + 1e-12
        a = np.abs(r) / (HUBER_K * sc)
        sw = np.sqrt(np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12)))
        coef, *_ = np.linalg.lstsq(np.vstack([Df * sw[:, None], reg_D]), np.r_[yf * sw, reg_y], rcond=None)
    return coef


def _clip(e: np.ndarray) -> np.ndarray:
    med = float(np.median(e))
    sc = 1.4826 * float(np.median(np.abs(e - med))) + 1e-12
    return np.clip(e, med - CLIP_SD * sc, med + CLIP_SD * sc)


def _blocks(blk: np.ndarray) -> list[int]:
    return [int(b) for b in np.unique(blk) if b >= 0]


def _finish(x: np.ndarray, mu: np.ndarray, sig: np.ndarray, nu: np.ndarray) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (x - mu) / sig
        ll = student_t.t_logpdf_bits(z, np.where(np.isfinite(nu), nu, 5.0)) - np.log(sig) / student_t.LN2
    ll = np.where(np.isfinite(mu) & np.isfinite(sig) & (sig > 0), ll, np.nan)
    return {"mu": mu, "sig": sig, "nu": nu, "z": z, "ll": ll}


def code_length(model: dict, F: dict) -> tuple[float, int]:
    sc = (F["blk"] >= 0) & np.isfinite(model["ll"])
    return float(-np.sum(model["ll"][sc])), int(np.sum(sc))


class TooShort(ValueError, RuntimeError):
    """The table holds too few bars for any model."""


def to_grid(model: dict, F: dict, key: str = "ll") -> np.ndarray:
    out = np.full(F["n_grid"], np.nan, dtype=np.float64)
    out[F["idx"]] = model[key]
    return out


def _causal_parkinson_z(s: MarketStream, idx: np.ndarray, blk: np.ndarray) -> np.ndarray | None:
    """Strictly causal standardized lagged Parkinson log-range innovation (when OHLC exists)."""
    if not s.has_ohlc or s.high is None or s.low is None:
        return None
    hi = np.asarray(s.high, dtype=np.float64)
    lo = np.asarray(s.low, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = np.isfinite(hi) & np.isfinite(lo) & (hi > 0) & (lo > 0) & (hi >= lo)
        lr = np.where(valid, np.log(hi / np.maximum(lo, 1e-18)), np.nan)
        pk = np.where(valid, np.log((lr * lr) / (4.0 * math.log(2.0)) + 1e-12), np.nan)
    # Shift by 1 bar so value at bar t uses only bar t-1's range (strictly past-only).
    pk_lag = _lag(pk, 1)[idx]
    out = np.zeros(idx.size, dtype=np.float64)
    for b in _blocks(blk):
        tr = np.flatnonzero((blk < b) & np.isfinite(pk_lag))
        te = np.flatnonzero((blk == b) & np.isfinite(pk_lag))
        if tr.size < 30 or te.size == 0:
            continue
        mu_pk = float(np.mean(pk_lag[tr]))
        sd_pk = float(np.std(pk_lag[tr])) + 1e-6
        out[te] = np.clip((pk_lag[te] - mu_pk) / sd_pk, -4.0, 4.0)
    return out


def _causal_vol_surprise_z(s: MarketStream, idx: np.ndarray, blk: np.ndarray, bins: np.ndarray) -> np.ndarray | None:
    """Strictly causal lagged log-volume surprise relative to past same-slot median."""
    vol = np.asarray(s.volume, dtype=np.float64)
    if not np.isfinite(vol).any():
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        lv = np.where(vol > 0, np.log(vol), np.nan)
    lv_lag = _lag(lv, 1)[idx]
    b_lag = np.r_[0, bins[:-1]]
    out = np.zeros(idx.size, dtype=np.float64)
    for b in _blocks(blk):
        tr = np.flatnonzero((blk < b) & np.isfinite(lv_lag))
        te = np.flatnonzero((blk == b) & np.isfinite(lv_lag))
        if tr.size < 100 or te.size == 0:
            continue
        # Simple fast same-bin mean + global fallback (strictly past-only)
        cnt = np.bincount(b_lag[tr], minlength=seasonal.NBIN)
        sm = np.bincount(b_lag[tr], weights=lv_lag[tr], minlength=seasonal.NBIN)
        gmean = float(np.mean(lv_lag[tr]))
        bmean = np.where(cnt >= 5, sm / np.maximum(cnt, 1), gmean)
        dev_tr = lv_lag[tr] - bmean[b_lag[tr]]
        sd = float(np.std(dev_tr)) + 1e-6
        out[te] = np.clip((lv_lag[te] - bmean[b_lag[te]]) / sd, -4.0, 4.0)
    return out


def factor_arrays(
    s: MarketStream,
    stream_mode: str,
    factor: str,
    min_win: int = 12,
    long_ret: bool = False,
    causal_return: bool = True,
    intercept_only: bool = False,
) -> dict:
    """Build compressed scored arrays for factor ``r`` or ``f`` (no global state).

    When ``causal_return=True`` (default), factor ``r`` NEVER includes contemporaneous ``s.f``
    in ``D``; lagged flow terms (strictly ``<= t-1``) are retained when ``stream_mode == 'with_flow'``.
    When ``intercept_only=True``, omits all lag/mean regressors (for parsimonious daily members).
    """
    n = s.r.size
    st = 1 if s.bar_steps >= 288 else int(s.bar_steps)

    def _l(a, k):
        return _lag(a, k * st)

    if factor == "f":
        x = s.f
        lags = [np.where(np.isfinite(v), v, 0.0) for v in (_l(s.f, k) for k in (1, 2, 3))]
        D = np.column_stack([np.ones(n)] + lags)
    elif stream_mode == "with_flow" and not causal_return:
        x = s.r
        D = np.column_stack([np.ones(n), s.f])
    else:
        x = s.r
        D = np.ones((n, 1), dtype=np.float64)

    ok = np.isfinite(x) & np.all(np.isfinite(D), axis=1)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return {"x": np.zeros(0), "D": np.zeros((0, D.shape[1])), "idx": idx, "blk": np.zeros(0, np.int64),
                "bin": np.zeros(0, np.int64), "dow": np.zeros(0, np.int64), "lags": np.zeros((0, 0)),
                "lm": np.zeros((0, 0)), "n_grid": n, "bar_steps": s.bar_steps}
    pres = s.presample[idx]
    b = s.block[idx].astype(np.int64)
    non_pre = b[~pres]
    b0 = int(non_pre.min()) if non_pre.size else int(b.min())
    blk = np.where(pres, -1, b - b0).astype(np.int64)

    # Adapt lag horizons on daily bars (a 2016-bar lag would be 8 years), or zero slopes if intercept_only.
    if intercept_only and factor == "r":
        lags = np.zeros((idx.size, 0), dtype=np.float64)
        lm = np.zeros((idx.size, 0), dtype=np.float64)
    elif s.bar_steps >= 288:
        lag_src = [_l(s.r, k) for k in (1, 2, 3, 5, 10)]
        if stream_mode == "with_flow":
            lag_src += [_l(s.f, k) for k in (1, 2, 5)]
        lags = np.column_stack([np.where(np.isfinite(v), v, 0.0) for v in lag_src])[idx]
        rw = (20, 60, 120) if long_ret else (20, 60)
        cols = [past_means(s.f, (5, 20, 60))] if stream_mode == "with_flow" else []
        cols.append(past_means(s.r, rw))
        lm = np.column_stack(cols)[idx]
    else:
        lag_src = [_l(s.r, k) for k in (1, 2, 3, 6, 12)]
        if stream_mode == "with_flow":
            lag_src += [_l(s.f, k) for k in (1, 3, 12)]
        lags = np.column_stack([np.where(np.isfinite(v), v, 0.0) for v in lag_src])[idx]
        fw = tuple(w for w in FLOW_WIN if w >= min_win)
        cols = [past_means(s.f, fw)] if stream_mode == "with_flow" else []
        cols.append(past_means(s.r, RET_WIN_LONG if long_ret else RET_WIN))
        lm = np.column_stack(cols)[idx]

    return {
        "x": x[idx].astype(np.float64),
        "D": D[idx].astype(np.float64),
        "idx": idx,
        "blk": blk,
        "bin": s.tod[idx].astype(np.int64),
        "dow": s.dow[idx].astype(np.int64),
        "lags": lags,
        "lm": lm,
        "vol": s.volume[idx].astype(np.float64),
        "day": s.day_index[idx].astype(np.int64),
        "n_grid": n,
        "bar_steps": s.bar_steps,
    }


def _min_past_bars(bar_steps: int) -> int:
    """Adaptive minimum past bars before scoring begins. A fixed bar count would skip years of daily data."""
    if bar_steps >= 288:
        return 60
    if bar_steps >= 48:
        return 120
    return 288


def _multi_step_1c(
    vh: dict[int, np.ndarray],
    te: np.ndarray,
    sv: np.ndarray,
    h_next: np.ndarray,
    g: dict,
    tgas: bool,
) -> None:
    """Exact closed-form E[sum_{m=1..H} sv_{p+m}^2 E[h_{p+m} | F_p]] given h_{p+1} | F_p."""
    om, al, be, nu = g["omega"], g["alpha"], g["beta"], g["nu"]
    q = al * (student_t.c_nu(nu) if tgas else nu / max(nu - 2.0, 1e-6)) + be
    i0 = int(te[0])
    j = te - i0
    for Hh, out in vh.items():
        end_idx = min(sv.size, int(te[-1]) + Hh + 1)
        a = sv[i0:end_idx] ** 2
        if a.size < int(te[-1]) - i0 + Hh + 1:
            pad = np.empty(int(te[-1]) - i0 + Hh + 1, dtype=np.float64)
            pad[:a.size] = a
            pad[a.size:] = a[-1] if a.size else 1.0
            a = pad
        ks = np.arange(0, Hh, dtype=np.float64)
        s_one = garch_fast._wsum(a, np.ones(Hh, dtype=np.float64))[j]
        if q < 1.0:
            v = om / (1.0 - q)
            out[te] = v * s_one + garch_fast._wsum(a, q ** ks)[j] * (h_next - v)
        else:
            out[te] = s_one * h_next + garch_fast._wsum(a, ks * om)[j]


def run_member(
    F: dict,
    member: str,
    cfg: EngineConfig,
    H: tuple[int, ...] = (),
    flow_tod_mean: bool = False,
    x_exo: np.ndarray | None = None,
    cache: dict | None = None,
    slopes: dict | None = None,
    fits: dict | None = None,
) -> dict:
    """Run one baseline ladder member prequentially using compiled analytical gradients.

    ``cache``: daily shapes shared by the members of one time zone. ``slopes``: regressions shared by all time zones (the
    regressors do not know the zone). ``fits``: volatility fits of this member by block. All three only save repeated work; the
    caller must give dicts that belong to these data."""
    x, blk, bins = F["x"], F["blk"], F["bin"]
    D = F["X"] if "X" in F else np.column_stack([F["D"], F["lags"], F["lm"]])
    dt = seasonal.daytype(F["dow"])
    n = x.size
    mu = np.full(n, np.nan, dtype=np.float64)
    sig = np.full(n, np.nan, dtype=np.float64)
    nu = np.full(n, np.nan, dtype=np.float64)
    vh = {int(Hh): np.full(n, np.nan, dtype=np.float64) for Hh in H}
    bar_steps = int(F.get("bar_steps", 1))
    min_past = _min_past_bars(bar_steps)
    is_daily = bar_steps >= 288
    ahead = np.zeros(0, dtype=np.int64)
    if vh and n:
        # Bars after the end of the table get the time-of-day widths of the bars one week earlier (and so also its closed hours).
        p0 = int(np.searchsorted(F["idx"], F["idx"][-1] - (7 if is_daily else 7 * 288), side="right"))
        ahead = p0 + np.arange(max(vh)) % (n - p0)

    is_b0 = member == "B0"
    is_har = member.startswith("B1HAR")
    is_b2c = member.startswith("B2C")
    is_tgas = member.startswith("B1MT")
    is_hx = member.startswith("B1HX")
    is_ix = member.startswith("B1IX")
    use_exo = bool(is_b2c and x_exo is not None and x_exo.shape[0] == n and np.any(x_exo != 0.0))

    start = None
    params = []

    def fitted(b, fit):
        g = fits.get(b) if fits is not None else None
        if g is None:
            g = fit()
            if fits is not None:
                fits[b] = g
        return g

    ckey = (D.shape[1], int(flow_tod_mean), int(is_daily))

    for b in _blocks(blk):
        tr = np.flatnonzero(blk < b)
        te = np.flatnonzero(blk == b)
        if tr.size < min_past or te.size == 0:
            continue
        kept = cache.get((ckey, b)) if cache is not None else None      # small tables only, never arrays as long as the data
        if kept is None:
            fprof = tab = None
            if is_daily and D.shape[1] <= 1:
                coef = float(np.median(x[tr]))
            elif is_daily:
                coef = _huber_ridge(D[tr], x[tr], cfg.daily_ridge_lambda)
            elif flow_tod_mean:
                fprof = seasonal.seasonal_mean_eb(x[tr], bins[tr], harmonics=cfg.season_harmonics)
                coef = _huber(D[tr], (x - fprof[bins])[tr])
            else:
                coef = slopes.get(b) if slopes is not None else None
                if coef is None:
                    coef = _huber(D[tr], x[tr])
                    if slopes is not None:
                        slopes[b] = coef
        else:
            coef, fprof, tab = kept
        if isinstance(coef, float):
            loc = np.full(n, coef, dtype=np.float64)
        else:
            loc = D @ coef if fprof is None else fprof[bins] + D @ coef
        if is_daily:
            sv = np.ones(n, dtype=np.float64)
        else:
            if tab is None:
                win = tr[blk[tr] >= b - cfg.season_w_blocks] if b >= cfg.season_w_min_blocks else tr
                tab = seasonal.seasonal_w(
                    x[win] - loc[win], bins[win], dt[win],
                    shrink=cfg.season_shrink, harmonics=cfg.season_harmonics,
                )
            sv = np.maximum(tab[dt, bins], 0.05)
        if cache is not None and kept is None:
            cache[(ckey, b)] = (coef, fprof, tab)

        if is_hx and is_daily and cfg.daily_day_factor:
            # weekend width: differs from 1 only when the market also trades Saturday or Sunday; pulled towards 1
            # with the weight of HX_DAY_PRIOR days, because a short history holds few weekends
            tab = seasonal.seasonal_w(x[tr] - loc[tr], bins[tr], dt[tr], shrink=cfg.season_shrink,
                                      harmonics=cfg.season_harmonics)
            cnt = np.bincount(dt[tr], minlength=3)[:, None]
            sv = np.maximum(((cnt * tab + HX_DAY_PRIOR) / (cnt + HX_DAY_PRIOR))[dt, bins], 0.05)

        sv_on = np.r_[sv, sv[ahead]]
        w0 = tr[max(0, tr.size - cfg.garch_cap)]
        iw = np.arange(w0, int(tr[-1]) + 1)
        e_win = (x[iw] - loc[iw]) / sv[iw]
        ir = np.arange(w0, int(te[-1]) + 1)
        e_run = (x[ir] - loc[ir]) / sv[ir]

        if is_ix or is_hx:
            e_mem = hx.limited(e_run, e_win.size)
        if is_ix:
            after = (bins[ir[-1]] + bar_steps) % 288 if ir[-1] + 1 >= n else bins[ir[-1] + 1]
            Fh = intraday.features(e_mem, np.r_[bins[ir], after], F["vol"][ir], intraday.bars_per_day(F["day"][iw]), e_win.size)
            g = fitted(b, lambda: hx.fit(Fh[: e_win.size], e_mem[: e_win.size], start=start))
            start = g["raw"]
            h_te = hx.scale(Fh[te - w0], g) ** 2
            if vh:
                hx.multi_step(vh, te, sv_on ** 2, e_mem, hx.scale(Fh[te - w0 + 1], g) ** 2, g["nu"],
                              cfg.intraday_forecast_persistence)
            g = {"mu": 0.0, "nu": g["nu"], "raw": g["raw"], "h0": float(np.var(e_win)) + 1e-12,
                 **{f"w{j}": float(v) for j, v in enumerate(g["w"])}}
            h_floor = 1e-6 * g["h0"]
        elif is_hx:
            Fh = hx.features(e_mem)
            g = fitted(b, lambda: hx.fit(Fh[: e_win.size], e_mem[: e_win.size], start=start, ridge=cfg.daily_forecast_ridge))
            start = g["raw"]
            h_te = hx.scale(Fh[te - w0], g) ** 2
            if vh:
                hx.multi_step(vh, te, sv_on ** 2, e_mem, hx.scale(Fh[te - w0 + 1], g) ** 2, g["nu"],
                              cfg.daily_forecast_persistence)
            g = {"mu": 0.0, "nu": g["nu"], "raw": g["raw"], "h0": float(np.var(e_win)) + 1e-12,
                 **{f"w{j}": float(v) for j, v in enumerate(g["w"])}}
            h_floor = 1e-6 * g["h0"]
        elif is_b0:
            g = fitted(b, lambda: garch_fast.fit_b0_t_fast(e_win, start=start))
            start = g["raw"]
            h_floor = 1e-6 * max(float(g["h0"]), 1e-12)
            h_val = max(float(g["h"]), h_floor)
            h_te = np.full(te.size, h_val, dtype=np.float64)
            if vh:
                i0 = int(te[0])
                j = te - i0
                for Hh, out in vh.items():
                    end_idx = min(sv_on.size, int(te[-1]) + Hh + 1)
                    a = sv_on[i0:end_idx] ** 2
                    if a.size < int(te[-1]) - i0 + Hh + 1:
                        pad = np.empty(int(te[-1]) - i0 + Hh + 1, dtype=np.float64)
                        pad[:a.size] = a
                        pad[a.size:] = a[-1] if a.size else 1.0
                        a = pad
                    out[te] = garch_fast._wsum(a, np.ones(Hh, dtype=np.float64))[j] * h_val
        elif is_har:
            g = fitted(b, lambda: garch_fast.fit_har_t_fast(e_win, start=start))
            start = g["raw"]
            h_floor = 1e-6 * max(float(g["h0"]), 1e-12)
            e_ext = np.r_[e_run, 0.0] if vh else e_run
            h_arr = garch_fast.har_t_h(e_ext, g["mu"], g["c0"], g["c1"], g["c2"], g["c3"], g["h0"], g["eps"])
            h_te = np.maximum(h_arr[te - w0], h_floor)
            if vh:
                garch_fast.multi_step_har(vh, te, w0, sv_on, e_ext, g)
        elif is_b2c:
            xv_fit = x_exo[iw] if use_exo else None
            xv_run = x_exo[ir] if use_exo else np.zeros(0, dtype=np.float64)
            g = fitted(b, lambda: garch_fast.fit_b2c_fast(e_win, x_exo=xv_fit, start=start))
            start = g["raw"]
            h_floor = 1e-6 * max(float(g["h0"]), 1e-12)
            if vh:
                e_ext = np.r_[e_run, 0.0]
                xv_ext = np.r_[xv_run, 0.0] if use_exo else xv_run
            else:
                e_ext = e_run
                xv_ext = xv_run
            q_arr, s_arr, h_arr = garch_fast.b2c_qs_h(
                e_ext, xv_ext, g["mu"], g["omega_q"], g["rho"], g["phi"],
                g["alpha_q"], g["alpha_s"], g["gamma_q"], g["gamma_s"], g["delta_x"],
                g["nu"], g["h0"], student_t._GL_U, student_t._GL_WT,
            )
            h_te = np.maximum(h_arr[te - w0], h_floor)
            if vh:
                q_n = q_arr[te - w0 + 1]
                s_n = np.maximum(s_arr[te - w0 + 1], h_floor - q_n)
                garch_fast.multi_step_b2c(vh, te, sv_on, q_n, s_n, g)
        else:
            e_fit = _clip(e_win) if not is_tgas else e_win
            g = fitted(b, lambda: (garch_fast.fit_tgas_fast if is_tgas else garch_fast.fit_garch_t_fast)(e_fit, start))
            start = g["raw"]
            h_floor = 1e-6 * max(float(g["h0"]), 1e-12)
            if not is_tgas:
                med = float(np.median(e_win))
                sc = 1.4826 * float(np.median(np.abs(e_win - med))) + 1e-12
                e_run = np.clip(e_run, med - CLIP_SD * sc, med + CLIP_SD * sc)
            e_ext = np.r_[e_run, 0.0] if vh else e_run
            h_arr = (
                student_t.tgas_h(e_ext, g["mu"], g["omega"], g["alpha"], g["beta"], g["nu"], g["h0"])
                if is_tgas
                else student_t.garch_h(e_ext, g["mu"], g["omega"], g["alpha"], g["beta"], g["h0"])
            )
            h_te = np.maximum(h_arr[te - w0], h_floor)
            if vh:
                _multi_step_1c(vh, te, sv_on, np.maximum(h_arr[te - w0 + 1], h_floor), g, is_tgas)

        sb = sv[te]
        mu[te] = loc[te] + sb * g["mu"]
        sig[te] = sb * np.sqrt(np.maximum(h_te, h_floor))
        nu[te] = g["nu"]
        params.append({"block": b, **{k: float(v) for k, v in g.items() if k not in ("raw", "use_exo")}})

    out = _finish(x, mu, sig, nu)
    out["params"] = params
    for Hh, arr in vh.items():
        out[f"vh{Hh}"] = arr
    return out


def parse_member_spec(spec: str) -> tuple[str, str, str]:
    """Parse 'B2CL@NY+FM' or 'B2C+PK@UTC' into (base_member, zone, suffix)."""
    suffix = ""
    s = spec
    if "@" in s:
        s, zone = s.split("@", 1)
    else:
        zone = "UTC"
    if "+" in s:
        base, suffix = s.split("+", 1)
    else:
        base = s
    return base, zone, suffix


def _inputs(s: MarketStream, fac: str, group: tuple, cache: dict) -> dict:
    """Regressors of one group of members, the same in every time zone."""
    kept = cache.setdefault("inputs", {})
    if group not in kept:
        long_ret, _, cr, intercept_only = group
        F = factor_arrays(s, "with_flow" if s.has_flow else "returns_only", fac, min_win=12, long_ret=long_ret,
                          causal_return=cr, intercept_only=intercept_only)
        F["X"] = np.column_stack([F["D"], F["lags"], F["lm"]])
        kept[group] = F
    return kept[group]


@one_blas_thread()
def fit_member(
    s: MarketStream,
    fac: str,
    spec: str,
    cfg: EngineConfig,
    H: tuple[int, ...] = (),
    cache: dict | None = None,
    causal_return: bool | None = None,
) -> tuple[dict, dict]:
    """Fit one named member spec (e.g. 'B2CL@NY', 'B2C+PK@UTC', 'B1MT+FM@LON') on ``s``."""
    base, zone, suffix = parse_member_spec(spec)
    sz = s.with_zone(zone)
    intercept_only = (base == "B0" or base.endswith("0"))
    long_ret = base.endswith("L")
    cr = cfg.causal_return_forecast if causal_return is None else bool(causal_return)
    group = (long_ret, fac, cr, intercept_only)
    F0 = _inputs(s, fac, group, cache if cache is not None else {})
    F = {**F0, "bin": sz.tod[F0["idx"]].astype(np.int64)}      # a zone changes only the time of day
    flow_tod_mean = (suffix == "FM")
    x_exo = None
    if suffix == "PK":
        x_exo = _causal_parkinson_z(sz, F["idx"], F["blk"])
    elif suffix == "VS":
        x_exo = _causal_vol_surprise_z(sz, F["idx"], F["blk"], F["bin"])
    # Share cache keyed cleanly by (zone, long_ret, flow_tod_mean, fac, causal_return, intercept_only)
    local_cache = slopes = fits = None
    if cache is not None:
        ck = (zone, long_ret, flow_tod_mean, fac, cr, intercept_only)
        local_cache = cache.setdefault(ck, {})
        slopes = cache.setdefault("slopes", {}).setdefault(group, {})
        fits = cache.setdefault("fits", {}).setdefault((fac, spec), {})
    m = run_member(F, base, cfg, H=H, flow_tod_mean=flow_tod_mean, x_exo=x_exo, cache=local_cache, slopes=slopes, fits=fits)
    return m, F


def carry_over(old: dict, s: MarketStream, fac: str, spec: str) -> dict:
    """Store for one member on a longer table, filled with all blocks that a fit on its first part has already solved.

    A block uses earlier rows only. So when the first rows of both tables are equal, its solution is equal too. That is
    compared here, number by number; an empty store comes back when anything differs."""
    base, zone, suffix = parse_member_spec(spec)
    group = (base.endswith("L"), fac, old["cr"], base == "B0" or base.endswith("0"))
    new: dict = {}
    A = old.get("inputs", {}).get(group)
    if A is None or suffix in ("PK", "VS") or base.startswith(("B1HX", "B1IX")):      # these read more columns than compared here
        return new
    B, m = _inputs(s, fac, group, new), A["x"].size
    same = 0 < m <= B["x"].size and all(np.array_equal(A[k], B[k][:m]) for k in ("x", "X", "idx", "blk", "dow"))
    if not same or (np.diff(B["blk"]) < 0).any() or not np.array_equal(old["tod"][zone][A["idx"]], s.with_zone(zone).tod[A["idx"]]):
        return new
    last = int(A["blk"][-1])
    ck = (zone, base.endswith("L"), suffix == "FM", *group[1:])
    new["slopes"] = {group: {b: v for b, v in old.get("slopes", {}).get(group, {}).items() if b <= last}}
    new[ck] = {k: v for k, v in old.get(ck, {}).items() if k[1] <= last}
    new["fits"] = {(fac, spec): {b: v for b, v in old.get("fits", {}).get((fac, spec), {}).items() if b <= last}}
    return new


def _beside(s, beside, cfg, cr, cache) -> dict:
    spec, H = beside
    m, F = fit_member(s, "r", spec, cfg, H=H, cache=cache, causal_return=cr)
    return {k: to_grid(m, F, k) for k in ("mu", "sig", "nu") + tuple(f"vh{int(h)}" for h in H)}


def _prepare(s, fac, specs, cr, cache) -> None:
    """Regressions that several members need, solved block by block on several cores before the members start."""
    jobs = []
    for sp in specs:
        base, _, suffix = parse_member_spec(sp)
        group = (base.endswith("L"), fac, cr, base == "B0" or base.endswith("0"))
        if s.bar_steps >= 288 or suffix == "FM" or group in cache.setdefault("inputs", {}):
            continue
        F = _inputs(s, fac, group, cache)
        store = cache.setdefault("slopes", {}).setdefault(group, {})

        def solve(b, F=F, store=store):
            tr = np.flatnonzero(F["blk"] < b)
            store[b] = _huber(F["X"][tr], F["x"][tr])

        need = _min_past_bars(int(F["bar_steps"]))
        jobs += [partial(solve, b) for b in _blocks(F["blk"]) if (F["blk"] < b).sum() >= need and (F["blk"] == b).any()]
    run_all(jobs)


@one_blas_thread()
def ladder(
    s: MarketStream,
    cfg: EngineConfig | None = None,
    H: tuple[int, ...] = (),
    causal_return: bool | None = None,
    past_choice: bool = False,
    beside: tuple[str, tuple[int, ...]] | None = None,
    keep: dict | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, float]], dict[str, dict[str, np.ndarray]]]:
    """Run the prequential MDL ladder over all configured members x zones.

    ``past_choice``: for returns, average all members, weighted by their score over all earlier days, so that no later bar
    takes part. Without it one member, the best over the whole table, serves all days.
    ``beside``: one more member for returns and its horizons. It takes no part in the choice; its forecast comes back as
    ``grids["beside"]``. ``keep``: an empty dict that gets the solved regressions and fits, for ``carry_over``.
    """
    cfg = cfg or EngineConfig()
    cr = cfg.causal_return_forecast if causal_return is None else bool(causal_return)
    zones = ("UTC",) if s.bar_steps >= 288 else cfg.bstar_zones
    best: dict[str, str] = {}
    bits: dict[str, dict[str, float]] = {}
    grids: dict[str, dict[str, np.ndarray]] = {}

    for fac in ("r", "f"):
        if fac == "f" and not s.has_flow:
            best[fac] = "none"
            bits[fac] = {}
            n = s.ts.size
            grids[fac] = {k: np.full(n, np.nan, dtype=np.float64) for k in ("z", "nu", "mu", "sig")}
            continue
        if s.bar_steps >= 288 and fac == "r":
            members = cfg.daily_bstar_members
        elif fac == "f":
            members = tuple(m for m in cfg.bstar_members if not m.endswith("L"))
        else:
            members = cfg.bstar_members
        specs = []
        for mem in members:
            for z in zones:
                specs.append(f"{mem}@{z}")
                if fac == "f" and cfg.flow_tod_mean_mdl and mem.startswith("B1MT"):
                    specs.append(f"{mem}+FM@{z}")
                if fac == "r" and s.bar_steps < 288 and cfg.use_ohlc_range_mdl and s.has_ohlc and mem.startswith("B2C") and not mem.endswith("0"):
                    specs.append(f"{mem}+PK@{z}")
                if fac == "r" and s.bar_steps < 288 and cfg.use_vol_surprise_mdl and np.isfinite(s.volume).any() and mem.startswith("B2C") and not mem.endswith("0"):
                    specs.append(f"{mem}+VS@{z}")
        keys = ("z", "nu", "mu", "sig") + (tuple(f"vh{int(h)}" for h in H) if fac == "r" else ())
        # shared by all members: inputs, regressions and daily shapes
        cache: dict = {"cr": cr, "tod": {z: s.with_zone(z).tod for z in zones}}
        if keep is not None:
            keep[fac] = cache

        def score(sp, fac=fac, keys=keys, cache=cache):
            m, F = fit_member(s, fac, sp, cfg, H=H if fac == "r" else (), cache=cache, causal_return=cr)
            cl, cnt = code_length(m, F)
            return (cl, {k: to_grid(m, F, k) for k in ("ll", *keys)}) if cnt > 0 and math.isfinite(cl) else None

        if n_cores() > 1:
            _prepare(s, fac, specs, cr, cache)
        jobs = {sp: partial(score, sp) for sp in specs}
        if fac == "r" and beside:
            jobs["beside"] = partial(_beside, s, beside, cfg, cr, cache)
        order = sorted(jobs, key=lambda sp: not sp.startswith("B2C")) if n_cores() > 1 else list(jobs)       # the slowest members first
        done = dict(zip(order, run_all([jobs[sp] for sp in order])))
        if "beside" in done:
            grids["beside"] = done.pop("beside")
        found = {sp: v for sp, v in done.items() if v is not None}
        cand = {sp: found[sp] for sp in specs if sp in found}
        if not cand:
            raise TooShort(f"the table is too short for a forecast: {int(np.isfinite(s.r).sum())} usable bars. Give at least a year of daily bars, or some months of shorter bars")
        pick = min(cand, key=lambda k: cand[k][0])
        best[fac] = pick
        bits[fac] = {k: v[0] for k, v in cand.items()}
        if fac == "r" and past_choice and len(cand) > 1:
            w = _past_weights(np.stack([g["ll"] for _, g in cand.values()]), np.asarray(s.ts_sec) // 86_400)
            grids[fac] = {k: _average([g[k] for _, g in cand.values()], w, how)
                          for k, how in (("mu", "plain"), ("nu", "harmonic"), *((k, "geometric") for k in keys if k not in ("z", "mu", "nu")))}
            grids[fac]["z"] = (np.asarray(s.r, dtype=np.float64) - grids[fac]["mu"]) / grids[fac]["sig"]
        else:
            grids[fac] = {k: cand[pick][1][k] for k in keys}
    return best, bits, grids


def _past_weights(ll: np.ndarray, day: np.ndarray, bits: float = 10.0) -> np.ndarray:
    """Weights of the members (rows) on every bar: equal on the first day, then doubled for each ``bits`` of lead in the total score of earlier days."""
    total = np.cumsum(np.where(np.isfinite(ll).all(0), ll, 0.0), axis=1)
    i = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    past = np.where(i > 0, total[:, np.maximum(i - 1, 0)], 0.0)
    w = 2.0 ** np.maximum((past - past.max(0)) / bits, -60.0)
    return np.repeat(w / w.sum(0), np.diff(np.r_[i, len(day)]), axis=1)


def _average(rows: list[np.ndarray], w: np.ndarray, how: str) -> np.ndarray:
    """Weighted average of the members' forecasts; NaN where a member has none."""
    out = np.zeros(w.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        for x, v in zip(rows, w):
            out += v * (np.log(x) if how == "geometric" else 1.0 / x if how == "harmonic" else x)
        return np.exp(out) if how == "geometric" else 1.0 / out if how == "harmonic" else out


def moment_variance(
    r_bp: np.ndarray,
    mu_bp: np.ndarray,
    sig_bp: np.ndarray,
    dof: np.ndarray | None = None,
    bars_per_day: int = 288,
    window_days: int = 30,
    mode: str = "eb_winsor",
    shrink_m0: float = 200.0,
    clip_u: float = 100.0,
) -> np.ndarray:
    """Strictly causal 1-step variance forecast (bp^2).

    Modes:
      - ``model``     : pure Student-t implied variance sigma^2 * nu / (nu - 2)
      - ``raw``       : rolling 30-day empirical variance scale (sigma^2 * past mean of z^2)
      - ``eb_winsor`` : past 30-day winsorized z^2 shrunk empirically toward nu/(nu-2)
      - ``ewma``      : causal EWMA of winsorized z^2 (span = window_days * bars_per_day / 3)
    """
    r_bp = np.asarray(r_bp, dtype=np.float64)
    mu_bp = np.asarray(mu_bp, dtype=np.float64)
    sig_bp = np.asarray(sig_bp, dtype=np.float64)
    if dof is not None:
        nu = np.where(np.isfinite(dof), np.asarray(dof, dtype=np.float64), 5.0)
        theo = nu / np.maximum(nu - 2.0, 0.25)
    else:
        theo = np.full_like(sig_bp, 5.0 / 3.0)

    if mode == "model":
        return sig_bp * sig_bp * theo

    with np.errstate(invalid="ignore", divide="ignore"):
        u = ((r_bp - mu_bp) / sig_bp) ** 2
    w = max(20, int(window_days * max(1, bars_per_day)))
    min_p = max(10, w // max(1, window_days))

    if mode == "raw":
        c = pd.Series(u).rolling(w, min_periods=min_p).mean().shift(1).to_numpy()
        return sig_bp * sig_bp * c

    u_clip = np.where(np.isfinite(u), np.minimum(u, float(clip_u)), np.nan)
    s = pd.Series(u_clip)
    if mode == "ewma":
        span = max(20, w // 3)
        c = s.ewm(span=span, min_periods=min_p).mean().shift(1).to_numpy()
        return sig_bp * sig_bp * np.where(np.isfinite(c), c, theo)

    # Default: eb_winsor (empirical-Bayes shrinkage toward Student-t nu/(nu-2))
    cnt = s.rolling(w, min_periods=1).count().shift(1).fillna(0.0).to_numpy()
    mean_u = s.rolling(w, min_periods=1).mean().shift(1).to_numpy()
    mean_u = np.where(np.isfinite(mean_u), mean_u, theo)
    m0 = float(shrink_m0)
    c = (cnt * mean_u + m0 * theo) / (cnt + m0)
    return sig_bp * sig_bp * c


def multi_step_variance(var_bp2: np.ndarray, sigma_bp: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """Scale multi-step expected scale^2 path ``vh`` by the causal 1-step moment factor."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (
            np.asarray(var_bp2, dtype=np.float64)
            / np.maximum(np.asarray(sigma_bp, dtype=np.float64) ** 2, 1e-30)
            * np.asarray(vh, dtype=np.float64)
        )


def aci_interval_scales(
    y_sum: np.ndarray,
    mu_sum: np.ndarray,
    sig_sum: np.ndarray,
    horizon: int,
    alpha: float = 0.10,
    gamma: float = 0.01,
    warmup: int = 40,
) -> np.ndarray:
    """Strictly causal Gibbs-Candes Adaptive Conformal Inference (ACI) interval scale multiplier.

    For bar t, the realized H-step outcome ``y_sum[t]`` is only observed at bar ``t + H``.
    Updates ``alpha_t`` strictly from past finalized observations ``i <= t - H``, returning
    per-bar half-width ``q_t * sig_sum[t]`` targeting exact ``1 - alpha`` marginal coverage.
    """
    n = y_sum.size
    q_mult = np.full(n, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.abs(y_sum - mu_sum) / np.maximum(sig_sum, 1e-12)
    alpha_t = float(alpha)
    history: list[float] = []
    # Pending ring buffer: observation at t completes at t + horizon
    for t in range(n):
        rel = t - int(horizon)
        if rel >= 0 and np.isfinite(scores[rel]):
            sc = float(scores[rel])
            # Update alpha_t using the interval that was actually issued at rel
            if np.isfinite(q_mult[rel]):
                err = 1.0 if sc > q_mult[rel] else 0.0
                alpha_t = max(0.005, min(0.50, alpha_t + gamma * (alpha - err)))
            history.append(sc)
        if len(history) >= warmup:
            # Finite-sample conformal quantile at level 1 - alpha_t
            lvl = max(0.01, min(0.999, 1.0 - alpha_t))
            arr = np.asarray(history[-1000:], dtype=np.float64)
            q_mult[t] = float(np.quantile(arr, lvl))
    return q_mult

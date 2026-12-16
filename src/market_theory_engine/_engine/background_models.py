"""Generic baseline member 'B1M' for the B* ladder.

Generic forms only: no ARFIMA and no closed-form generator GARCH-t equations. B1M = B1L (from
background_ladder, mode 'B1L') plus:
  1. MULTI-HORIZON FLOW AVERAGES in the location of BOTH factors: past means of signed flow over the last
     12 / 48 / 288 / 2016 bars (bars t-w .. t-1; invalid bars skipped). For flow this absorbs long memory in the
     flow; for returns (returns given current flow) it lets the return equation price the flow SURPRISE against
     the long-horizon flow forecast (a propagator-type background; Bouchaud et al. 2004) instead of against
     short lags only. Also past means of returns over 48 / 288 bars (generic slow drift / reversal) in both factors.
  2. ROBUST location: Huber IRLS (k = 1.345 x MAD scale, 4 iterations) instead of OLS, so outliers do not move
     the coefficients.
  3. ROBUST heavy-tail scale: the GARCH(1,1)-t variance is fitted AND run on residuals clipped at +-8 robust sd
     (1.4826 x MAD), so one jump does not inflate the variance of the following hours; the coded density stays
     Student-t on the raw residual. The GARCH fit is overflow-safe.
Everything is past-only: block b uses coefficients fitted on blocks < b (prequential), as B1."""
import math

import numpy as np
from numba import njit
from scipy.optimize import minimize

from . import background_ladder
from .student_t import _garch_t_negll, garch_h

FLOW_WIN = (12, 48, 288, 2016)
NL_WIN = (3, 12, 48, 288)                    # [B2N] horizons of the generic nonlinear-background features
RET_WIN = (48, 288)
CLIP_SD = 8.0
HUBER_K = 1.345


def past_means(x, wins):
    """Mean of x over bars t-w .. t-1 for each w (invalid bars skipped; 0 where no valid past bar)."""
    v = np.isfinite(x)
    x0 = np.where(v, x, 0.0)
    cs = np.r_[0.0, np.cumsum(x0)]
    cn = np.r_[0.0, np.cumsum(v.astype(float))]
    n = x.size
    out = []
    for w in wins:
        t = np.arange(n)
        a = np.maximum(t - w, 0)
        s = cs[t] - cs[a]
        c = cn[t] - cn[a]
        out.append(np.where(c > 0, s / np.maximum(c, 1.0), 0.0))
    return np.column_stack(out)


# Members: slowly varying return states (5-day return sums) predict flow in nuisance-only worlds - a return path
# integrates flow surprises, and with long-memory flow past surprises predict future flow. The flow equation had
# return means only up to 288 bars, so this adds a symmetric multi-horizon background: return means over the SAME
# horizons as the flow means (up to 2016 bars) in both factors, and boosted-correction features to 1440 bars.
RET_WIN_LONG = (48, 288, 864, 2016)
NL_WIN_LONG = (3, 12, 48, 288, 1440)


def factor_arrays(s, stream, factor, min_win=12, long_ret=False):
    """bp.factor_arrays + F['lm'] = the generic long-horizon columns at the factor's scored bars.
    min_win: drop the flow windows shorter than min_win."""
    F = background_ladder.factor_arrays(s, stream, factor)
    fw = tuple(w for w in FLOW_WIN if w >= min_win)
    cols = [past_means(s["f"], fw)] if stream in ("S-B", "S-B+") else []
    cols.append(past_means(s["r"], RET_WIN_LONG if long_ret else RET_WIN))
    F["lm"] = np.column_stack(cols)[F["idx"]]
    ar = np.abs(s["r"])                                # [B2N] generic smooth-background features (past only)
    nw = NL_WIN_LONG if long_ret else NL_WIN
    F["nl"] = np.column_stack([past_means(s["r"], nw), past_means(ar, nw),
                               past_means(s["f"], nw)])[F["idx"]]
    return F


def _huber(D, y, iters=4):
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    for _ in range(iters):
        r = y - D @ coef
        sc = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        a = np.abs(r) / (HUBER_K * sc)
        w = np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12))
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)
    return coef


def _clip(e):
    med = np.median(e)
    sc = 1.4826 * np.median(np.abs(e - med)) + 1e-12
    return np.clip(e, med - CLIP_SD * sc, med + CLIP_SD * sc)


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def fit_garch_t_safe(e, start=None):
    """stt.fit_garch_t with overflow-safe transforms (same model and parameterisation)."""
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12

    def unpack(p):
        pers, share = _sig(p[1]), _sig(p[2])
        alpha, beta = pers * share, pers * (1.0 - share)
        omega = v * (1.0 - pers) * math.exp(min(p[3], 50.0))
        nu = 2.05 + math.exp(min(p[4], 6.0))
        return p[0], omega, alpha, beta, nu

    def f(p):
        mu, omega, alpha, beta, nu = unpack(p)
        if nu > 200 or omega <= 0:
            return 1e300
        return _garch_t_negll(e, mu, omega, alpha, beta, nu, v)

    if start is None:
        start = np.array([float(np.mean(e)), 2.5, -2.0, 0.0, math.log(3.0)])
    res = minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 3000})
    mu, omega, alpha, beta, nu = unpack(res.x)
    return {"mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "nu": nu, "h0": v, "raw": res.x}


# ------------------------------------------------------------------------------------------------------------------
# SCORE-DRIVEN Student-t volatility (Beta-t-GARCH; Creal, Koopman & Lucas 2013; Harvey 2013): a clipped-at-8-sd
# recursion either under-reacts (real feedback after big moves hidden) or over-reacts (an isolated jump inflates h
# for hours); this recursion bounds the influence of huge moves. h_t = omega + alpha * w_t * d^2 + beta * h_{t-1}
# with
# w_t = (nu + 1) / (nu - 2 + d^2 / h_{t-1}): an ordinary move updates h like GARCH, a huge move has BOUNDED influence
# (w d^2 <= (nu + 1) h). Fitted by maximum likelihood on the raw residuals (no clipping needed).
@njit(cache=True)
def tgas_h(e, mu, omega, alpha, beta, nu, h0):
    n = e.shape[0]
    h = np.empty(n)
    h[0] = h0
    for t in range(1, n):
        d = e[t - 1] - mu
        w = (nu + 1.0) / (nu - 2.0 + d * d / h[t - 1])
        h[t] = omega + alpha * w * d * d + beta * h[t - 1]
    return h


@njit(cache=True)
def _tgas_negll(e, mu, omega, alpha, beta, nu, h0):
    n = e.shape[0]
    c = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi)
    h = h0
    s = 0.0
    for t in range(n):
        if t > 0:
            d = e[t - 1] - mu
            w = (nu + 1.0) / (nu - 2.0 + d * d / h)
            h = omega + alpha * w * d * d + beta * h
        z = (e[t] - mu) / math.sqrt(h)
        s += c - 0.5 * math.log(h) - (nu + 1.0) / 2.0 * math.log1p(z * z / nu)
    return -s


def fit_tgas(e, start=None):
    e = np.ascontiguousarray(e, dtype=np.float64)
    v = float(np.var(e)) + 1e-12

    def unpack(p):
        pers, share = _sig(p[1]), _sig(p[2])
        alpha, beta = pers * share, pers * (1.0 - share)
        omega = v * (1.0 - pers) * math.exp(min(p[3], 50.0))
        nu = 2.5 + math.exp(min(p[4], 6.0))          # nu > 2.5: the score weight stays finite
        return p[0], omega, alpha, beta, nu

    def f(p):
        mu, omega, alpha, beta, nu = unpack(p)
        if nu > 200 or omega <= 0:
            return 1e300
        return _tgas_negll(e, mu, omega, alpha, beta, nu, v)

    if start is None:
        start = np.array([float(np.mean(e)), 2.5, -2.0, 0.0, math.log(3.0)])
    res = minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 3000})
    mu, omega, alpha, beta, nu = unpack(res.x)
    return {"mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "nu": nu, "h0": v, "raw": res.x}


def run_b1m(F, robust=True, daytype=False, clip_run=True, tgas=False):
    """clip_run False: the
    GARCH parameters are still FITTED on clipped residuals (robust estimation), but the variance is RUN on the raw
    residuals, so it reacts to every large move (an isolated outlier costs some bits; it creates no false actor)."""
    x, blk, bins = F["x"], F["blk"], F["bin"]
    D = np.column_stack([F["D"], F["lags"], F["lm"]])
    dt = background_ladder.daytype(F["dow"])
    mu, sig, nu = (np.full(x.size, np.nan) for _ in range(3))
    start, params = None, []
    for b in background_ladder._blocks(blk):
        tr = np.flatnonzero(blk < b)
        te = np.flatnonzero(blk == b)
        if tr.size < 288:                             # a block with no past data (masked months):
            continue                                  # left unscored (NaN), as presample bars
        coef = _huber(D[tr], x[tr]) if robust else np.linalg.lstsq(D[tr], x[tr], rcond=None)[0]
        loc = D @ coef
        if daytype:   # generic time-of-day x day-type scale (B1W form: weekday / Saturday / Sunday, most recent
            # 26 weekly blocks): a time-of-day-only scale cannot follow a day-type level change (a weekend
            # volatility step leaks into Saturday/Monday volatility clocks)
            win = tr[blk[tr] >= b - background_ladder.W_WEEKS] if b >= background_ladder.W_MIN_BLOCKS else tr
            tab = background_ladder.seasonal_w(x[win] - loc[win], bins[win], dt[win])
            sv = tab[dt, bins]
        else:
            sv = background_ladder.seasonal(x[tr] - loc[tr], bins[tr])[bins]
        w0 = tr[max(0, tr.size - background_ladder.GARCH_CAP)]
        iw = np.arange(w0, tr[-1] + 1)
        e_win = (x[iw] - loc[iw]) / sv[iw]
        e_fit = _clip(e_win) if (robust and not tgas) else e_win
        g = fit_tgas(e_fit, start) if tgas else fit_garch_t_safe(e_fit, start)
        start = g["raw"]
        ir = np.arange(w0, te[-1] + 1)
        e_run = (x[ir] - loc[ir]) / sv[ir]
        if robust and clip_run and not tgas:
            med = np.median(e_win)
            sc = 1.4826 * np.median(np.abs(e_win - med)) + 1e-12
            e_run = np.clip(e_run, med - CLIP_SD * sc, med + CLIP_SD * sc)
        h = (tgas_h(e_run, g["mu"], g["omega"], g["alpha"], g["beta"], g["nu"], g["h0"]) if tgas else
             garch_h(e_run, g["mu"], g["omega"], g["alpha"], g["beta"], g["h0"]))
        sb = sv[te]
        mu[te] = loc[te] + sb * g["mu"]
        sig[te] = sb * np.sqrt(h[te - w0])
        nu[te] = g["nu"]
        params.append({"block": b, "n_coef": int(coef.size), **{k: float(v) for k, v in g.items() if k != "raw"}})
    out = background_ladder._finish(x, mu, sig, nu)
    out["params"] = params
    return out


# ------------------------------------------------------------------------------------------------------------------
# B2N captures smooth nonlinear dependence (e.g. STAR-style trend flow, volatility that answers |r| more strongly
# than GARCH(1,1) on clipped residuals) so it is not credited to CROSS / STATE-X actors even with the decile
# information rival. = B1MW + a GENERIC boosted correction of the standardised residual u (location on u,
# log-scale on log(|u| + 0.01)), as background_ladder.run_b2 but:
#   - features = PAST values only, no calendar / clock / day features (so timed actors stay actors): lags of u
#     (1, 2, 3, 6, 12), past means of r, |r| and f over 3 / 12 / 48 / 288 bars, realised scale of u over 12 / 48 / 288;
#   - SMOOTHNESS by design: min_data_in_leaf = 2000 (a leaf needs ~4 % of a world's bars), 15 leaves, 100 rounds -
#     a dependence carried by rare extreme triggers (an episodic actor) cannot form a leaf, a broad smooth one can;
#   - cross-fitted calibration (model on blocks < b - 4, t calibration on blocks b-4 .. b-1); the model is
#     refitted every REFIT blocks (speed); B2N = B1MW until 20,000 past residuals exist.
B2N_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 2000,
              "feature_fraction": 0.8, "bagging_fraction": 1.0, "bagging_freq": 0, "seed": 1001,
              "deterministic": True, "force_row_wise": True, "num_threads": 1, "verbose": -1}
B2N_ROUNDS = 100
B2N_MIN = 10_000
REFIT = 1                 # blocks here are calendar MONTHS (pipeline.load_world), so refit every block
B2N_CAL = 1               # calibration slice = the previous month

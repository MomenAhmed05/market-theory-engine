# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false
"""Prequential baseline ladders for 5-minute price/flow streams.

A stream is coded factor by factor (a flow/return pair: flow then returns given flow; or returns only). Each
factor is a compressed array of its scored bars in time order (bars where the factor value and its location
design are finite). Block = ISO calendar week (blk = -1 for pre-sample bars). Every quantity used for block b
is fitted on bars before block b only and held fixed inside block b (GARCH variance updated bar by bar from
past bars).

B0: iid Student-t per factor (MLE on all past bars).
B1: two-step plug-in: OLS location (flow: const + AR(3); returns: const [+ lambda * flow_t on flow/return
    streams]), S(bin) = mean |location residual| per 5-min time-of-day bin (count-weighted mean 1),
    GARCH(1,1)-t MLE on e = residual / S(bin) over the last 400,000 past bars.
B2: B1 + LightGBM corrections of the B1-standardised residual u (location on u, log-scale on log(|u|+0.01))."""

import numpy as np

from .student_t import LN2, t_logpdf_bits

GARCH_CAP = 400_000
B2_MIN = 10_000
LGB_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 500,
              "feature_fraction": 0.8, "bagging_fraction": 1.0, "bagging_freq": 0, "seed": 1001,
              "deterministic": True, "force_row_wise": True, "num_threads": 12, "verbose": -1}
LGB_ROUNDS = 200
NBIN = 288


def _lag(a, k):
    return np.concatenate([np.full(k, np.nan), a[:-k]])


def factor_arrays(s, stream, factor):
    """Compressed scored arrays of one factor. stream in {'S-B', 'S-C', 'S-N2'}; factor in {'f', 'r'}."""
    n = s["r"].size
    st = int(s.get("bar_steps", 1))                    # [ANY BAR SIZE] lags count NATIVE bars (5-min data: st = 1)

    def _lag(a, k):
        k = k * st
        return np.concatenate([np.full(k, np.nan), a[:-k]])
    plus = stream == "S-B+"                                              # Arm S: o factor + o terms (sec 2)
    if plus:
        o = s["o"]
        o0 = np.where(np.isfinite(o), o, 0.0)
        miss = (~np.isfinite(o)).astype(float)
    if factor == "o":
        x = o
        lags = [np.where(np.isfinite(v), v, 0.0) for v in (_lag(o, k) for k in (1, 2, 3))]
        D = np.column_stack([np.ones(n)] + lags)
    elif factor == "f":
        x = s["f"]
        lags = [_lag(s["f"], k) for k in (1, 2, 3)]
        lags = [np.where(np.isfinite(v), v, 0.0) for v in lags]          # invalid lag bar -> 0 (G4)
        D = np.column_stack([np.ones(n)] + lags + ([o0, miss] if plus else []))
    elif plus:
        x = s["r"]
        D = np.column_stack([np.ones(n), s["f"], o0, miss])
    elif stream == "S-B":
        x = s["r"]
        D = np.column_stack([np.ones(n), s["f"]])
    else:
        x = s["r"]
        D = np.ones((n, 1))
    ok = np.isfinite(x) & np.all(np.isfinite(D), axis=1)
    idx = np.flatnonzero(ok)
    pres = s["presample"][idx]
    b = s["block"][idx].astype(np.int64)
    b0 = b[~pres].min()
    blk = np.where(pres, -1, b - b0).astype(np.int64)
    ts = s["ts"][idx]
    day = ts.day
    me = np.asarray(ts.is_month_end) if hasattr(ts, "is_month_end") else np.zeros(idx.size, bool)
    # B1L lag block: return lags 1, 2, 3, 6, 12 and, when flow is coded, flow lags 1, 3, 12; missing -> 0
    lag_src = [_lag(s["r"], k) for k in (1, 2, 3, 6, 12)]
    if stream in ("S-B", "S-B+"):
        lag_src += [_lag(s["f"], k) for k in (1, 3, 12)]
    lags = np.column_stack([np.where(np.isfinite(v), v, 0.0) for v in lag_src])[idx]
    return {"x": x[idx].astype(np.float64), "D": D[idx], "idx": idx, "blk": blk,
            "bin": s["tod"][idx].astype(np.int64), "dow": s["dow"][idx].astype(np.int64),
            "me": me, "fd": np.asarray(day == 1), "n_grid": n, "lags": lags,
            "flow_lags": None if stream not in ("S-B", "S-B+") else np.column_stack([_lag(s["f"], k)[idx] for k in (1, 3, 12)])}


def _blocks(blk):
    return [int(b) for b in np.unique(blk) if b >= 0]


def _finish(x, mu, sig, nu):
    z = (x - mu) / sig
    ll = t_logpdf_bits(z, np.where(np.isfinite(nu), nu, 5.0)) - np.log(sig) / LN2
    ll = np.where(np.isfinite(mu), ll, np.nan)
    return {"mu": mu, "sig": sig, "nu": nu, "z": z, "ll": ll}


def seasonal(eps, bins):
    sums = np.bincount(bins, weights=np.abs(eps), minlength=NBIN)
    cnts = np.bincount(bins, minlength=NBIN)
    s = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    s = np.where(np.isfinite(s), s, np.nanmean(s))
    return s / (np.sum(s * cnts) / max(cnts.sum(), 1))


W_WEEKS = 26           # B1W seasonal window (most recent 26 weekly blocks of past bars)
W_MIN_BLOCKS = 4       # B1W uses the expanding window until 4 past blocks exist


def daytype(dow):
    """0 = Mon-Fri, 1 = Sat, 2 = Sun."""
    return np.where(dow == 5, 1, np.where(dow == 6, 2, 0)).astype(np.int64)


def seasonal_w(eps, bins, dt):
    """B1W separable seasonal scale on the given (past, windowed) bars: S_tod(bin) x D(day-type),
    S_tod = mean |eps| per bin (count-weighted mean 1), D = mean |eps / S_tod| per day-type (mean 1).
    Returns a (3, 288) table."""
    s_tod = seasonal(eps, bins)
    a = np.abs(eps) / s_tod[bins]
    cnt = np.bincount(dt, minlength=3)
    d = np.where(cnt > 0, np.bincount(dt, weights=a, minlength=3) / np.maximum(cnt, 1), np.nan)
    d = np.where(np.isfinite(d), d, 1.0)
    d = d / (np.sum(d * cnt) / max(cnt.sum(), 1))
    return d[:, None] * s_tod[None, :]


CAL_BLOCKS = 4          # calibration slice = the last 4 weekly blocks before the predicted block


def code_length(model, F):
    """Total prequential code length in bits over scored bars (the -n*log2(delta) term excluded)."""
    sc = F["blk"] >= 0
    return float(-np.nansum(model["ll"][sc])), int(np.isfinite(model["ll"][sc]).sum())


def to_grid(model, F, key="ll"):
    out = np.full(F["n_grid"], np.nan)
    out[F["idx"]] = model[key]
    return out

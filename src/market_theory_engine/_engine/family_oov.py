"""OOV (out-of-vocabulary): propose-distill-verify family.

Some real mechanisms do not fit the fixed program families. This family lets a generic learned proposer find
where structure lives, turns the proposal into one readable feature-tail program, and keeps the program only
if the proposer passes an out-of-sample gate calibrated on pure-background control worlds.

1. PROPOSE. Three gradient-boosted tree heads (LightGBM) on a generic feature matrix F (lags and rolling sums
   of returns and flow, log volume ratio, log open-interest change, moving-average distances, drawdown, a
   realized-volatility ratio, time-of-day) predict three targets on the next bar: the standardised return z,
   its absolute value |z| and the flow f. The first two thirds of the training window are the fit span; each
   head is scored by the Spearman correlation between prediction and target on the last third (gate window).
2. VERIFY. The gate threshold of each head is the 0.9833 quantile of the same correlation on 36 pure-background
   control worlds (data/oov_gate.json). A head whose gate-window correlation clears its threshold is accepted;
   the frozen calibration keeps the false-claim rate of accepted proposals at the control-world level.
3. DISTILL. The head's extreme prediction bars (top 1% for |z|; top 2% on both sides for the signed heads) are
   the bars it flags. The distilled program is the single feature tail (feature, side, threshold at the
   training-span quantile q) that best recovers those flagged bars on the training span (F1 score). Its kernel
   is LOC (signed return), VOL (return scale) or FLOW (flow level); the response window w_post in
   {1, 3, 6, 12, 24} and the sign are chosen by prequential bits on the training span.
Accepted programs' episode bars (bars t+1 .. t+w_post after a trigger bar t) are the family's output.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from . import fitting

BPD = 288
WPOSTS = (1, 3, 6, 12, 24)
QS = (0.005, 0.01, 0.02, 0.05)
GATE_DEFAULT = {"loc": 0.1157, "abs": 0.2596, "flow": 0.1551}
_GATE_CACHE = None


def gate_thresholds(cfg=None):
    """Frozen gate thresholds per proposer head."""
    global _GATE_CACHE
    if cfg is not None and cfg.get("oov_gate"):
        return {k: float(v) for k, v in cfg["oov_gate"].items()}
    if _GATE_CACHE is None:
        p = pathlib.Path(__file__).resolve().parents[1] / "data" / "oov_gate.json"
        if p.exists():
            _GATE_CACHE = json.loads(p.read_text(encoding="utf-8"))["gate"]
        else:
            _GATE_CACHE = dict(GATE_DEFAULT)
    return _GATE_CACHE


def _blk(s):
    blk = np.where(s["presample"], -1, s["block"] - s["block"][~s["presample"]].min())
    return blk.astype(np.int64)


def features(s):
    """Generic feature matrix F (DataFrame, columns in fixed order), z and f on the world grid."""
    n = len(s["ts"])
    r = np.nan_to_num(np.asarray(s["r"], float) / 1e4, nan=0.0)
    sd = pd.Series(r).pow(2).ewm(span=BPD, min_periods=12).mean().shift(1).bfill().pow(0.5).to_numpy()
    sd = np.maximum(sd, 1e-9)
    z = np.clip(r / sd, -15.0, 15.0)
    f = np.nan_to_num(np.asarray(s["f"], float), nan=0.0)
    vol = np.asarray(s["volume"], float)
    lv = np.log(np.maximum(vol, 1e-9))
    lvr = lv - pd.Series(lv).rolling(BPD, min_periods=12).median().to_numpy()
    oi_raw = np.asarray(s["oi"], float) if s.get("oi") is not None else np.ones(n)
    oi = np.log(np.maximum(pd.Series(oi_raw).ffill().bfill().to_numpy(), 1e-9))
    lp = np.log(np.maximum(np.asarray(s["close"], float), 1e-12))
    X = {}
    for k in range(6):
        X[f"z{k}"] = np.roll(z, k)
        X[f"f{k}"] = np.roll(f, k)
    for k in range(3):
        X[f"az{k}"] = np.abs(np.roll(z, k))
    cz, cf = np.r_[0, np.cumsum(z)], np.r_[0, np.cumsum(f)]
    idx = np.arange(1, n + 1)
    for w in (6, 24, BPD):
        X[f"sz{w}"] = cz[idx] - cz[np.maximum(idx - w, 0)]
        X[f"sf{w}"] = cf[idx] - cf[np.maximum(idx - w, 0)]
    X["lv0"], X["lv1"] = lvr, np.roll(lvr, 1)
    for w in (1, 6, 24):
        X[f"doi{w}"] = oi - np.roll(oi, w)
    for w in (BPD, 2 * BPD):
        ema = pd.Series(lp).ewm(span=w).mean().to_numpy()
        dev = lp - ema
        X[f"ema{w}"] = dev / np.maximum(pd.Series(dev).rolling(10 * BPD, min_periods=BPD).std().bfill().to_numpy(), 1e-9)
        X[f"dmax{w}"] = (lp - pd.Series(lp).rolling(w, min_periods=12).max().to_numpy()) / sd
        X[f"dmin{w}"] = (lp - pd.Series(lp).rolling(w, min_periods=12).min().to_numpy()) / sd
    rv12 = pd.Series(r ** 2).rolling(12, min_periods=3).mean().to_numpy()
    rv288 = pd.Series(r ** 2).rolling(BPD, min_periods=12).mean().to_numpy()
    X["rvr"] = np.log((rv12 + 1e-20) / (rv288 + 1e-20))
    tod = np.asarray(s["tod"], float)
    X["tods"], X["todc"] = np.sin(2 * np.pi * tod / BPD), np.cos(2 * np.pi * tod / BPD)
    X["dow"] = np.asarray(s["dow"], float)
    F = pd.DataFrame(X)
    F.iloc[: 2 * BPD] = np.nan
    F = F.replace([np.inf, -np.inf], np.nan)
    return F, z, f


def _heads(F, z, f):
    """Three LightGBM heads: per head (Spearman rho on the gate window, prediction on the whole world, ok)."""
    import lightgbm as lgb
    from scipy.stats import rankdata
    n = F.shape[0]
    ys = {"loc": np.r_[z[1:], np.nan], "abs": np.r_[np.abs(z[1:]), np.nan], "flow": np.r_[f[1:], np.nan]}
    ntr = int(n * 2 / 3)
    ok = F.notna().all(axis=1).to_numpy()
    out = {}
    for name, y in ys.items():
        yc = np.clip(y, -8.0, 8.0)
        tr = np.flatnonzero((np.arange(n) < ntr - 1) & np.isfinite(yc) & ok)
        va = np.flatnonzero((np.arange(n) >= ntr) & np.isfinite(yc))
        if tr.size < 500 or va.size < 50:
            out[name] = (0.0, np.zeros(n), ok)
            continue
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=200,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=1,
                              verbose=-1)
        m.fit(F.iloc[tr], yc[tr])
        pred = m.predict(F.fillna(0.0))
        rho = float(np.corrcoef(rankdata(pred[va]), rankdata(yc[va]))[0, 1])
        if not np.isfinite(rho):
            rho = 0.0
        out[name] = (rho, pred, ok)
    return out, ntr


def _hit(pred, ok, name):
    """Bars flagged by one proposer head (its extreme predictions)."""
    p = np.where(ok, pred, np.nan)
    if name == "abs":
        thr = np.nanquantile(p, 0.99)
        return ok & (p >= thr)
    hi = np.nanquantile(p, 0.99)
    lo = np.nanquantile(p, 0.01)
    return ok & ((p >= hi) | (p <= lo))


def _distill_rule(F, hit, ntr):
    """Best single feature tail (feature, side, threshold, q) recovering the flagged bars on the training span."""
    X = F.to_numpy(float)
    n = X.shape[0]
    smask = np.zeros(n, bool)
    smask[2 * BPD:ntr] = True
    hs = hit & smask
    if int(hs.sum()) < 20:
        return None
    best = None
    for j, c in enumerate(F.columns):
        col = X[:, j]
        good = np.isfinite(col) & smask
        vals = col[good]
        if vals.size < 500:
            continue
        for q in QS:
            for side in (1, -1):
                thr = float(np.quantile(vals, 1 - q) if side > 0 else np.quantile(vals, q))
                rule = good & ((col >= thr) if side > 0 else (col <= thr))
                tp = int(np.sum(rule & hs))
                fp = int(np.sum(rule & ~hs))
                fn = int(np.sum(~rule & hs))
                f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
                if best is None or f1 > best["f1"]:
                    best = {"feature": c, "side": side, "q": float(q), "thr": thr, "f1": float(f1)}
    return best


def _tick_from_F(F, prog):
    col = F[prog["feature"]].to_numpy(float)
    fin = np.isfinite(col)
    if prog["side"] > 0:
        return fin & (col >= prog["thr"])
    return fin & (col <= prog["thr"])


def trigger(s, prog):
    F, _, _ = features(s)
    return _tick_from_F(F, prog)


def episode_mask(tick, w_post):
    """Bars t+1 .. t+w_post after every trigger bar t."""
    n = tick.size
    m = np.zeros(n, bool)
    for d in range(1, int(w_post) + 1):
        if d >= n:
            break
        m[d:] |= tick[: n - d]
    return m


def episode_bars(s, prog):
    """Sorted unique bar indices of the program's episodes (the family's output)."""
    return np.flatnonzero(episode_mask(trigger(s, prog), int(prog["w_post"])))


def _fit_program(z, nu, blk, epi, kernel, sign):
    idx = np.flatnonzero(epi & np.isfinite(z))
    if idx.size == 0:
        return None
    z = np.asarray(z, float)
    nu = np.asarray(nu, float)
    if kernel == "VOL":
        return fitting.fit(z, nu, blk, scale_cols=[(idx, np.ones(idx.size))])
    return fitting.fit(z, nu, blk, loc_cols=[(idx, np.ones(idx.size))], loc_signs=[int(sign)])


def _factors(grids):
    zr = np.asarray(grids["r"]["z"], float)
    nur = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    zf = np.asarray(grids["f"]["z"], float)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0)
    return zr, nur, zf, nuf


# ---------------------------------------------------------------- v1.2: background-matched gate
# The v1.1 gate compared each head with ONE fixed threshold taken from controls of one generator; on pure noise
# from another generator it passed 71 % of worlds. A generic proposer can only be judged against a background of
# the SAME type: volatility clustering, flow persistence, volume-volatility links and similar stylised facts make
# any market partly predictable. v1.2 therefore learns, from a pool of pure-background control worlds of several
# generators, how predictable a background with given properties is, and asks whether THIS world is more
# predictable than its nearest background neighbours (localised, normalised conformal threshold). A world whose
# background lies outside the pool's span gets no OOV claim (abstention), never a guess.
HEAD_FEAT = {"loc": ["d_bnc", "d_zac2", "d_fz1", "d_lev", "tod", "d_kurt", "zero"],
             "abs": ["d_vc1", "vc_l", "d_lev", "d_vv", "d_fv", "tod", "d_kurt", "zero"],
             "flow": ["d_fac1", "d_fac3", "d_zf1", "d_fv", "d_vc1", "tod"]}
GATE_COLUMNS = [("rho", "loc"), ("rho", "abs"), ("rho", "flow"), ("T", "loc"), ("T", "abs"), ("T", "flow")]
_V12 = None


def _acf(x, lag):
    a, b = x[:-lag], x[lag:]
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 100:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _daily_median(a, b, lag=0):
    """Median over days of the within-day correlation of a_t with b_t+lag (robust to episodic mechanisms)."""
    n = (len(a) // BPD) * BPD
    A, B = a[:n].reshape(-1, BPD), b[:n].reshape(-1, BPD)
    out = []
    for x, y in zip(A, B):
        if lag:
            x, y = x[:-lag], y[lag:]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 50 or np.std(x[m]) == 0 or np.std(y[m]) == 0:
            continue
        out.append(np.corrcoef(x[m], y[m])[0, 1])
    return float(np.median(out)) if out else 0.0


def background_stats(s):
    """Background properties of a world (standard stylised-fact measures, mostly daily medians)."""
    r = np.asarray(s["r"], float) / 1e4
    sd = pd.Series(r).pow(2).ewm(span=BPD, min_periods=12).mean().shift(1).pow(0.5).to_numpy()
    z = np.clip(r / np.maximum(sd, 1e-12), -15, 15)
    az = np.abs(z)
    f = np.nan_to_num(np.asarray(s["f"], float))
    vol = np.maximum(np.nan_to_num(np.asarray(s["volume"], float)), 1e-9)
    lv = np.log(vol) - pd.Series(np.log(vol)).rolling(BPD, min_periods=12).median().to_numpy()
    fut = pd.Series(az[::-1]).rolling(12, min_periods=6).mean().to_numpy()[::-1]
    fut = np.r_[fut[1:], np.nan]
    ts = pd.DatetimeIndex(s["ts"])
    tod = (ts.hour * 12 + ts.minute // 5).to_numpy()
    prof = pd.Series(az).groupby(tod).mean()
    rr = r[np.isfinite(r)]
    zd = z[: (len(z) // BPD) * BPD].reshape(-1, BPD)
    kd = [np.log(np.mean(x ** 4) / max(np.mean(x ** 2) ** 2, 1e-30)) for x in zd
          if np.isfinite(x).all() and np.mean(x ** 2) > 0]
    return {"vc_l": float(np.mean([_acf(az, k) for k in (12, 24, 48, 96, 144, 288)])),
            "tod": float(prof.std() / max(prof.mean(), 1e-12)), "zero": float(np.mean(rr == 0)),
            "d_vc1": _daily_median(az, az, 1), "d_bnc": _daily_median(z, z, 1), "d_fac1": _daily_median(f, f, 1),
            "d_fac3": _daily_median(f, f, 3), "d_vv": _daily_median(lv, az, 1),
            "d_fv": _daily_median(np.abs(f), az, 1), "d_fz1": _daily_median(f, z, 1), "d_zf1": _daily_median(z, f, 1),
            "d_lev": _daily_median(z, fut, 0), "d_zac2": _daily_median(z, z, 2),
            "d_kurt": float(np.median(kd)) if kd else 0.0}


def _tstat(y, epi, span):
    m = span & np.isfinite(y)
    e = m & epi
    ne = int(e.sum())
    if ne < 10 or m.sum() < 100:
        return 0.0
    sd = float(np.std(y[m]))
    if sd <= 0:
        return 0.0
    return float((y[e].mean() - y[m].mean()) / (sd / np.sqrt(ne)))


def program_strength(F, z, f, tick, name, ntr):
    """In-sample strength T of a distilled program on the training span: the largest t of (target in episode bars
    minus all bars) over w_post and direction (loc: direction * z, abs: |z|, flow: direction * f)."""
    n = len(z)
    tr = np.zeros(n, bool)
    tr[2 * BPD:ntr] = True
    base = {"loc": z, "abs": np.abs(z), "flow": f}[name]
    best = None
    for w in WPOSTS:
        epi = episode_mask(tick, w)
        for sg in ((1,) if name == "abs" else (1, -1)):
            t = _tstat(sg * base, epi, tr)
            if best is None or t > best:
                best = t
    return float(best)


class _MatchedColumn:
    """Threshold for one gate statistic: k nearest pool controls (standardised background properties of the head)
    give mu, sd; threshold = mu + q sd with q = (1 - alpha_col) quantile of the leave-one-out standardised pool
    residuals; in span iff the k-th neighbour distance <= the 0.99 quantile of the same leave-one-out distance."""

    def __init__(self, X, R, k, alpha_col, dmax_q):
        self.mu_x, self.sd_x = X.mean(0), X.std(0) + 1e-12
        self.Z = (X - self.mu_x) / self.sd_x
        self.R, self.k = R, k
        res, dk = [], []
        for i in range(len(X)):
            d = np.sqrt(((self.Z - self.Z[i]) ** 2).sum(1))
            d[i] = np.inf
            nn = np.argsort(d)[:k]
            dk.append(d[nn[-1]])
            mu, sd = R[nn].mean(), max(R[nn].std(ddof=1), 1e-4)
            res.append((R[i] - mu) / sd)
        self.q = float(np.quantile(np.array(res), 1 - alpha_col))
        self.dmax = float(np.quantile(dk, dmax_q))

    def __call__(self, x):
        d = np.sqrt((((x - self.mu_x) / self.sd_x - self.Z) ** 2).sum(1))
        nn = np.argsort(d)[: self.k]
        mu, sd = self.R[nn].mean(), max(self.R[nn].std(ddof=1), 1e-4)
        return float(mu + self.q * sd), bool(d[nn[-1]] <= self.dmax)


def matched_gate():
    """The v1.2 gate model, built once from the shipped pool table (data/oov_gate_v12.json)."""
    global _V12
    if _V12 is None:
        p = pathlib.Path(__file__).resolve().parents[1] / "data" / "oov_gate_v12.json"
        g = json.loads(p.read_text(encoding="utf-8"))
        pool = g["pool"]
        cols = {}
        alpha_col = float(g["alpha"]) / len(GATE_COLUMNS)
        for stat, head in GATE_COLUMNS:
            X = np.array([[w["bg"][f] for f in HEAD_FEAT[head]] for w in pool])
            R = np.array([w[stat][head] for w in pool])
            cols[(stat, head)] = _MatchedColumn(X, R, int(g["k"]), alpha_col, float(g["dmax_q"]))
        _V12 = {"cols": cols, "meta": {k: v for k, v in g.items() if k != "pool"}}
    return _V12


def oov_family(s, grids, cfg):
    """Search stage: propose with the gated heads, distil a rule, return candidates with positive search gain.

    cfg["oov_gate_mode"]: "matched" (v1.2, default) or "fixed" (v1.1 thresholds, kept for reproduction)."""
    n = len(s["ts"])
    mode = (cfg or {}).get("oov_gate_mode", "matched")
    if int(s.get("bar_steps", 1)) != 1:           # features and gate pool are built for 5-minute bars only
        note = "OOV family runs on 5-minute bars only (features and gate pool are 5-minute); no claim"
        return {"accepted": False, "accepted_list": [], "proposed": [], "gate_mode": mode, "background": None,
                "heads": {h: {"passed": False, "abstained": ["bar_size"]} for h in ("loc", "abs", "flow")},
                "note": note, "best": None, "G": None}
    F, z_ret, f_raw = features(s)
    heads, ntr = _heads(F, z_ret, f_raw)
    thrs = gate_thresholds(cfg)
    zr, nur, zf, nuf = _factors(grids)
    blk = _blk(s)
    ok = F.notna().all(axis=1).to_numpy()
    tmask = np.zeros(n, bool)
    tmask[:ntr] = True
    proposed, heads_info = [], {}
    bg = background_stats(s) if mode == "matched" else None
    gm = matched_gate() if mode == "matched" else None
    for name in ("loc", "abs", "flow"):
        rho, pred, _ = heads[name]
        hit = _hit(pred, ok, name)
        rule = _distill_rule(F, hit, ntr)
        if mode == "matched":
            T = program_strength(F, z_ret, f_raw, _tick_from_F(F, rule), name, ntr) if rule is not None else 0.0
            x = np.array([bg[f] for f in HEAD_FEAT[name]])
            info = {"rho": float(rho), "T": float(T)}
            passed, abstain = False, []
            for stat, val in (("rho", rho), ("T", T)):
                thr, inspan = gm["cols"][(stat, name)](x)
                info[f"thr_{stat}"] = thr
                info[f"in_span_{stat}"] = inspan
                if not inspan:
                    abstain.append(stat)
                elif val > thr:
                    passed = True
            info["passed"] = passed
            info["abstained"] = abstain
            heads_info[name] = info
        else:
            passed = bool(rho > float(thrs.get(name, 1.0)))
            heads_info[name] = {"rho": float(rho), "thr": float(thrs.get(name, 1.0)), "passed": passed}
        if not passed:
            continue
        if rule is None:
            continue
        kernel = {"loc": "LOC", "abs": "VOL", "flow": "FLOW"}[name]
        z, nu = (zf, nuf) if kernel == "FLOW" else (zr, nur)
        tick = _tick_from_F(F, rule)
        best = None
        for w in WPOSTS:
            epi = episode_mask(tick, w)
            for sgn in ((0,) if kernel == "VOL" else (1, -1)):
                fr = _fit_program(z, nu, blk, epi, kernel, sgn)
                if fr is None:
                    continue
                gs = float(fr.gains[tmask[fr.bars]].sum())
                if best is None or gs > best["gain"]:
                    best = {"w_post": int(w), "sign": int(sgn), "gain": gs}
        if best is None:
            continue
        prog = {"feature": rule["feature"], "side": int(rule["side"]), "q": float(rule["q"]),
                "thr": float(rule["thr"]), "w_post": best["w_post"], "kernel": kernel,
                "sign": best["sign"], "f1": float(rule["f1"])}
        proposed.append({"program": prog, "G_search": float(best["gain"])})
    accepted = list(proposed)
    return {"accepted": bool(accepted), "accepted_list": accepted, "proposed": proposed, "heads": heads_info,
            "gate_mode": mode, "background": bg,
            "best": accepted[0]["program"] if accepted else None,
            "G": float(accepted[0]["G_search"]) if accepted else None}


def confirm_test(s, grids, prog, win, n_null, seed):
    """Confirmation window test of one distilled program: gain in bits on the window and whole-day-shift nulls."""
    from .confirm_sequential import _draws
    F, _, _ = features(s)
    tick = _tick_from_F(F, prog)
    w_post = int(prog["w_post"])
    kernel = prog["kernel"]
    sign = int(prog.get("sign", 0))
    zr, nur, zf, nuf = _factors(grids)
    z, nu = (zf, nuf) if kernel == "FLOW" else (zr, nur)
    blk = _blk(s)

    def gain_of(t):
        epi = episode_mask(t, w_post)
        fr = _fit_program(z, nu, blk, epi, kernel, sign)
        if fr is None:
            return -1.0
        return float(fr.gains[win[fr.bars]].sum())

    g = gain_of(tick)
    rng = np.random.default_rng(seed)

    def draw(_k):
        sh = int(rng.integers(7, 61)) * BPD
        return gain_of(np.roll(tick, sh))

    nulls = _draws(draw, g, n_null)
    return g, nulls

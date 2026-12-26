"""Residual OOV 2.0: self-contained residual propose-distill-verify family.

How it works:
  1. Predicts next-bar ``B*`` residuals (z_r[t+1], |z_r[t+1]|, z_f[t+1]), NOT raw returns/flow.
  2. Self-contained whole-day circular-shift Spearman gate on the last 1/3 gate window:
     requires NO external 402-world generator pool and stays calibrated on ANY unseen generator.
  3. Distills passing heads into the best 1-feature tail OR 2-feature conjunction (depth-2 rule,
     transparently charged +log2(#pairs) in l_struct).
  4. Verifies the DISTILLED rule itself with prequential ``discovery.fitting.fit`` gain > 0 AND
     a circular whole-day-shift null on the gate window (p_rule <= alpha_oov).
  5. Adapts lags cleanly to any native bar size via ``s.bar_steps``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..stream import MarketStream
from . import fitting, nulls

WPOSTS = (1, 3, 6, 12, 24)
QS = (0.002, 0.005, 0.01, 0.02, 0.05)
Q2 = (0.05, 0.10, 0.15, 0.20)
FWD_W = 6
FWD_DECAY = 0.7


def _exp_fwd_target(arr: np.ndarray, w: int = FWD_W, decay: float = FWD_DECAY) -> np.ndarray:
    """Strictly causal exponentially-weighted forward target over bars t+1 .. t+w."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= w:
        return out
    ws = np.array([decay ** k for k in range(w)], dtype=np.float64)
    num = np.zeros(n - w, dtype=np.float64)
    den = np.zeros(n - w, dtype=np.float64)
    for k in range(w):
        sl = x[k + 1 : n - w + k + 1]
        ok = np.isfinite(sl)
        num += np.where(ok, ws[k] * sl, 0.0)
        den += np.where(ok, ws[k], 0.0)
    out[: n - w] = np.where(den > 0.0, num / np.maximum(den, 1e-12), np.nan)
    return out


def _bpd(s: MarketStream) -> int:
    return 1 if s.bar_steps >= 288 else max(1, int(round(288 / max(1, s.bar_steps))))


def build_features(s: MarketStream, zr: np.ndarray, zf: np.ndarray | None = None) -> pd.DataFrame:
    """Strictly past-only generic feature matrix on ``s`` (works at any bar spacing)."""
    bpd = _bpd(s)
    n = s.ts.size
    z = np.clip(np.nan_to_num(np.asarray(zr, dtype=np.float64), nan=0.0), -15.0, 15.0)
    has_f = bool(s.has_flow and zf is not None and np.isfinite(zf).any())
    f = np.clip(np.nan_to_num(np.asarray(zf if has_f else np.zeros(n), dtype=np.float64), nan=0.0), -15.0, 15.0)
    f_raw = np.nan_to_num(np.asarray(s.f, dtype=np.float64), nan=0.0) if s.has_flow else np.zeros(n)

    def _lag(a: np.ndarray, k: int) -> np.ndarray:
        return np.r_[np.full(min(k, n), np.nan), a[:-k]] if k > 0 and k < n else (a.copy() if k == 0 else np.full(n, np.nan))

    X: dict[str, np.ndarray] = {}
    for k in range(6):
        X[f"z{k}"] = _lag(z, k)
        if has_f:
            X[f"f{k}"] = _lag(f, k)
            X[f"fr{k}"] = _lag(f_raw, k)
    for k in range(3):
        X[f"az{k}"] = np.abs(_lag(z, k))
    cz = np.r_[0.0, np.cumsum(z)]
    cf = np.r_[0.0, np.cumsum(f)]
    cfr = np.r_[0.0, np.cumsum(f_raw)]
    idx = np.arange(1, n + 1)
    for w in sorted({max(2, bpd // 48), max(4, bpd // 12), bpd}):
        X[f"sz{w}"] = cz[idx] - cz[np.maximum(idx - w, 0)]
        if has_f:
            X[f"sf{w}"] = cf[idx] - cf[np.maximum(idx - w, 0)]
            X[f"sfr{w}"] = cfr[idx] - cfr[np.maximum(idx - w, 0)]

    vol = np.asarray(s.volume, dtype=np.float64)
    if np.isfinite(vol).any():
        lv = np.log(np.maximum(vol, 1e-9))
        lvr = lv - pd.Series(lv).rolling(bpd, min_periods=max(4, bpd // 24)).median().to_numpy()
        X["lv0"] = lvr
        X["lv1"] = _lag(lvr, 1)

    if s.oi_varies:
        oi = np.log(np.maximum(pd.Series(s.oi).ffill().to_numpy(dtype=np.float64), 1e-9))
        for w in (1, 6, 24):
            d = oi - _lag(oi, w)
            d[w:] = np.where(np.isfinite(d[w:]), d[w:], 0.0)          # before the first value no change is known
            X[f"doi{w}"] = d

    close = np.asarray(s.close, dtype=np.float64)
    if np.isfinite(close).any():
        lp = np.log(np.maximum(close, 1e-12))
        sd_r = pd.Series(np.nan_to_num(s.r / 1e4, nan=0.0)).pow(2).ewm(span=bpd, min_periods=max(4, bpd // 24)).mean().shift(1).pow(0.5).to_numpy()
        sd_r = np.maximum(sd_r, 1e-9)
        for w in (bpd, 2 * bpd):
            ema = pd.Series(lp).ewm(span=w).mean().to_numpy()
            dev = lp - ema
            sc = np.maximum(pd.Series(dev).rolling(10 * bpd, min_periods=bpd).std().to_numpy(), 1e-9)
            X[f"ema{w}"] = dev / sc
            X[f"dmax{w}"] = (lp - pd.Series(lp).rolling(w, min_periods=max(4, bpd // 24)).max().to_numpy()) / sd_r
            X[f"dmin{w}"] = (lp - pd.Series(lp).rolling(w, min_periods=max(4, bpd // 24)).min().to_numpy()) / sd_r

    r_frac = np.nan_to_num(s.r / 1e4, nan=0.0)
    rv_s = pd.Series(r_frac ** 2).rolling(max(2, bpd // 24), min_periods=max(2, bpd // 96)).mean().to_numpy()
    rv_l = pd.Series(r_frac ** 2).rolling(bpd, min_periods=max(4, bpd // 24)).mean().to_numpy()
    X["rvr"] = np.log((rv_s + 1e-20) / (rv_l + 1e-20))
    X["tods"] = np.sin(2.0 * np.pi * s.tod_UTC.astype(np.float64) / 288.0)
    X["todc"] = np.cos(2.0 * np.pi * s.tod_UTC.astype(np.float64) / 288.0)
    X["dow"] = s.dow.astype(np.float64)

    F = pd.DataFrame(X)
    warm = min(2 * bpd, max(10, n // 10))
    F.iloc[:warm] = np.nan
    return F.replace([np.inf, -np.inf], np.nan)


def _circular_spearman_p(
    pred: np.ndarray,
    y: np.ndarray,
    day_bars: int,
    n_null: int = 199,
    seed: int = 17,
    k_stop: int | None = None,
) -> tuple[float, float]:
    """Exact self-contained whole-day circular-shift Spearman p-value with Besag-Clifford early stopping."""
    from scipy.stats import rankdata
    ok = np.isfinite(pred) & np.isfinite(y)
    if int(ok.sum()) < 100:
        return 0.0, 1.0
    p_v = pred[ok]
    y_v = y[ok]
    rp = rankdata(p_v)
    ry = rankdata(y_v)
    rp = rp - rp.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt(np.dot(rp, rp) * np.dot(ry, ry)))
    if den <= 0.0:
        return 0.0, 1.0
    obs = float(np.dot(rp, ry) / den)
    if obs <= 0.0:
        return obs, 1.0
    n = rp.size
    nd = max(2, n // max(1, day_bars))
    lo = min(7, max(1, nd // 6))
    hi = min(60, max(lo + 1, nd - lo))
    if hi <= lo:
        lo, hi = 1, max(2, nd - 1)
    rng = np.random.default_rng(int(seed))
    ge = 0
    drawn = 0
    for _ in range(int(n_null)):
        sh = int(rng.integers(lo, hi)) * max(1, day_bars)
        r_s = np.roll(ry, sh % n)
        drawn += 1
        if float(np.dot(rp, r_s) / den) >= obs:
            ge += 1
            if k_stop is not None and ge > k_stop:
                break
    return obs, (1.0 + float(ge)) / (1.0 + float(drawn))


def _distill_rules_topk(
    F: pd.DataFrame,
    hit: np.ndarray,
    smask: np.ndarray,
    allow_abs: bool = False,
    exclude_cols: tuple[str, ...] = (),
    top_k: int = 5,
    blk: np.ndarray | None = None,
    min_blocks: int = 2,
) -> list[dict]:
    """Top-K distinct-feature depth-1 tails (incl. optional symmetric |feature|) plus best depth-2 conjunction."""
    X = F.to_numpy(dtype=np.float64)
    cols = list(F.columns)
    excl = set(exclude_cols)
    hs = hit & smask
    if int(hs.sum()) < 15:
        return []
    use_blk = blk is not None and min_blocks > 1 and int(np.unique(blk[smask & (blk >= 0)]).size) >= min_blocks
    top1 = []
    top_pair_cands = []
    for j, c in enumerate(cols):
        if c in excl:
            continue
        col = X[:, j]
        good = np.isfinite(col) & smask
        vals = col[good]
        if vals.size < 300:
            continue
        best_j = None
        best_pair_j = None
        avals = np.abs(vals) if allow_abs else None
        acol = np.abs(col) if allow_abs else None
        for q in QS + Q2[1:]:
            sides = (1, -1, 0) if (allow_abs and q in QS) else (1, -1)
            for side in sides:
                if side == 0:
                    thr = float(np.quantile(avals, 1.0 - q))
                    rule = good & (acol >= thr)
                else:
                    thr = float(np.quantile(vals, 1.0 - q) if side > 0 else np.quantile(vals, q))
                    rule = good & ((col >= thr) if side > 0 else (col <= thr))
                if use_blk and int(np.unique(blk[rule & (blk >= 0)]).size) < min_blocks:
                    continue
                tp = int(np.sum(rule & hs))
                fp = int(np.sum(rule & ~hs))
                fn = int(np.sum(~rule & hs))
                f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
                cand_d = {"feature": c, "col_idx": j, "side": side, "q": float(q), "thr": thr, "f1": float(f1)}
                if q in QS and (best_j is None or f1 > best_j["f1"]):
                    best_j = cand_d
                if side != 0 and q in Q2 and (best_pair_j is None or f1 > best_pair_j["f1"]):
                    best_pair_j = cand_d
        if best_j is not None:
            top1.append(best_j)
        if best_pair_j is not None:
            top_pair_cands.append(best_pair_j)
    if not top1:
        return []
    top1.sort(key=lambda d: -d["f1"])
    out = [{k: v for k, v in d.items() if k != "col_idx"} | {"depth": 1} for d in top1[: max(1, int(top_k))]]

    # Check depth-2 conjunction among top-10 marginal features (captures rare AND interactions)
    best2 = None
    top_pair_cands.sort(key=lambda d: -d["f1"])
    cand = top_pair_cands[: min(10, len(top_pair_cands))]
    for a_i in range(len(cand)):
        a = cand[a_i]
        ma = np.isfinite(X[:, a["col_idx"]]) & smask & (
            (X[:, a["col_idx"]] >= a["thr"]) if a["side"] > 0 else (X[:, a["col_idx"]] <= a["thr"])
        )
        for b_i in range(a_i + 1, len(cand)):
            b = cand[b_i]
            mb = np.isfinite(X[:, b["col_idx"]]) & smask & (
                (X[:, b["col_idx"]] >= b["thr"]) if b["side"] > 0 else (X[:, b["col_idx"]] <= b["thr"])
            )
            rule = ma & mb
            if use_blk and int(np.unique(blk[rule & (blk >= 0)]).size) < min_blocks:
                continue
            tp = int(np.sum(rule & hs))
            if tp < 10:
                continue
            fp = int(np.sum(rule & ~hs))
            fn = int(np.sum(~rule & hs))
            f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
            if best2 is None or f1 > best2["f1"]:
                best2 = {
                    "depth": 2,
                    "feature": a["feature"], "side": a["side"], "q": a["q"], "thr": a["thr"],
                    "feature2": b["feature"], "side2": b["side"], "q2": b["q"], "thr2": b["thr"],
                    "f1": float(f1),
                }
    if best2 is not None and best2["f1"] > out[0]["f1"] + 0.03:
        out.insert(0, best2)
    return out


def _distill_rules(
    F: pd.DataFrame,
    hit: np.ndarray,
    smask: np.ndarray,
    allow_abs: bool = False,
    exclude_cols: tuple[str, ...] = (),
) -> dict | None:
    """Best depth-1 feature tail (incl. optional symmetric |feature| when ``allow_abs=True``) OR depth-2 conjunction."""
    rules = _distill_rules_topk(F, hit, smask, allow_abs=allow_abs, exclude_cols=exclude_cols, top_k=1, min_blocks=1)
    return rules[0] if rules else None


def _trigger_from_F(F: pd.DataFrame, prog: dict) -> np.ndarray:
    c1 = F[prog["feature"]].to_numpy(dtype=np.float64)
    s1 = int(prog["side"])
    if s1 == 0:
        m = np.isfinite(c1) & (np.abs(c1) >= prog["thr"])
    else:
        m = np.isfinite(c1) & ((c1 >= prog["thr"]) if s1 > 0 else (c1 <= prog["thr"]))
    if prog.get("depth", 1) == 2 and prog.get("feature2"):
        c2 = F[prog["feature2"]].to_numpy(dtype=np.float64)
        s2 = int(prog["side2"])
        if s2 == 0:
            m &= np.isfinite(c2) & (np.abs(c2) >= prog["thr2"])
        else:
            m &= np.isfinite(c2) & ((c2 >= prog["thr2"]) if s2 > 0 else (c2 <= prog["thr2"]))
    return m


def _episode_mask(tick: np.ndarray, w_post: int) -> np.ndarray:
    n = tick.size
    m = np.zeros(n, dtype=bool)
    for d in range(1, int(w_post) + 1):
        if d >= n:
            break
        m[d:] |= tick[: n - d]
    return m


def episode_bars_oov(s: MarketStream, prog: dict, zr: np.ndarray | None = None, zf: np.ndarray | None = None) -> np.ndarray:
    """Resolve episode bars of an OOV 2.0 program (returns cached bars if stored in prog)."""
    if "bars" in prog and prog["bars"] is not None:
        return np.unique(np.asarray(prog["bars"], dtype=np.int64))
    z_u = zr if zr is not None else np.zeros(s.ts.size, dtype=np.float64)
    F = build_features(s, z_u, zf)
    tick = _trigger_from_F(F, prog)
    sf = prog.get("sign_feat")
    if sf and sf in F.columns:
        bars, _ = _signed_episode(tick, F[sf].to_numpy(dtype=np.float64), int(prog["w_post"]))
        return np.unique(np.asarray(bars, dtype=np.int64))
    return np.flatnonzero(_episode_mask(tick, int(prog["w_post"])))


def episode_bars_for_grids(s: MarketStream, prog: dict, grids: dict, prior_n0: float = 30.0) -> np.ndarray:
    """Resolve exact OOV 2.0 episode bars from full-stream ``grids`` (mirrors ``run_oov_v2``)."""
    if "bars" in prog and prog["bars"] is not None:
        return np.unique(np.asarray(prog["bars"], dtype=np.int64))
    n = s.ts.size
    zr_raw = np.asarray(grids["r"]["z"], dtype=np.float64)
    nur = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    has_f = bool(s.has_flow and "f" in grids and np.isfinite(grids["f"]["z"]).any())
    zf_raw = np.asarray(grids["f"]["z"], dtype=np.float64) if has_f else np.full(n, np.nan)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0) if has_f else np.full(n, 5.0)
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    zr, zf = _residualize_oov(s, zr_raw, nur, zf_raw, nuf, blk, has_f, prior_n0)
    return episode_bars_oov(s, prog, zr, zf if has_f else None)


def _signed_episode(tick: np.ndarray, dir_arr: np.ndarray, w_post: int) -> tuple[np.ndarray, np.ndarray]:
    """Build signed episode bars and net direction in {-1, +1} over bars t+1 .. t+w_post."""
    tk_s = np.where(tick, np.sign(np.nan_to_num(dir_arr, nan=0.0)), 0.0)
    return _episode_from_signed_ticks(tk_s, w_post)


def _episode_from_signed_ticks(tk_s: np.ndarray, w_post: int) -> tuple[np.ndarray, np.ndarray]:
    n = tk_s.size
    acc = np.zeros(n, dtype=np.float64)
    for d in range(1, int(w_post) + 1):
        if d >= n:
            break
        acc[d:] += tk_s[: n - d]
    bars = np.flatnonzero(acc != 0.0)
    return bars, np.sign(acc[bars])


def _residualize_oov(
    s: MarketStream,
    zr: np.ndarray,
    nur: np.ndarray,
    zf: np.ndarray,
    nuf: np.ndarray,
    blk: np.ndarray,
    has_f: bool,
    prior_n0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal prequential background-rival residualization (flow AR/HAR, short-lag vol, volume-vol, diurnal)."""
    n = zr.size
    if n < 2000:
        return zr, zf
    bpd = _bpd(s)

    def _lag(a: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return a.copy()
        if k >= n:
            return np.full(n, np.nan, dtype=np.float64)
        return np.r_[np.full(k, np.nan, dtype=np.float64), a[:-k]]

    def _roll_sum_lag(a: np.ndarray, w: int) -> np.ndarray:
        fin = np.isfinite(a)
        cs = np.r_[0.0, np.cumsum(np.where(fin, a, 0.0))]
        out = np.full(n, np.nan, dtype=np.float64)
        if w < n:
            t = np.arange(w, n)
            out[w:] = cs[t] - cs[t - w]
        return out

    def _roll_logv_lag(a: np.ndarray, w: int) -> np.ndarray:
        fin = np.isfinite(a)
        c2 = np.r_[0.0, np.cumsum(np.where(fin, a * a, 0.0))]
        cn = np.r_[0, np.cumsum(fin.astype(np.int64))]
        out = np.full(n, np.nan, dtype=np.float64)
        if w < n:
            t = np.arange(w, n)
            cnt = cn[t] - cn[t - w]
            m2 = (c2[t] - c2[t - w]) / np.maximum(cnt, 1)
            out[w:] = np.where(cnt >= max(3, w // 4), np.log(np.maximum(m2, 1e-6)), np.nan)
        return out

    def _add(cols: list[tuple[np.ndarray, np.ndarray]], arr: np.ndarray) -> None:
        ix = np.flatnonzero(np.isfinite(arr) & (blk >= 0))
        if ix.size:
            cols.append((ix, arr[ix]))

    tod_ang = 2.0 * np.pi * s.tod_UTC.astype(np.float64) / 288.0
    sin_tod = np.sin(tod_ang)
    cos_tod = np.cos(tod_ang)

    # Return rivals: const + flow HAR (if flow exists); scale: vol HAR + short-lag symmetric vol + lv + af + leverage + diurnal
    idx_c = np.flatnonzero(blk >= 0)
    r_loc: list[tuple[np.ndarray, np.ndarray]] = [(idx_c, np.ones(idx_c.size, dtype=np.float64))]
    if has_f:
        for w in (12, 48, 288):
            _add(r_loc, _roll_sum_lag(zf, w))
    r_sc: list[tuple[np.ndarray, np.ndarray]] = []
    for w in (12, 48, 288):
        _add(r_sc, _roll_logv_lag(zr, w))
    for w in (6, 24):
        _add(r_sc, np.clip(_roll_sum_lag(zr, w), -6.0, 6.0))
    zr_l1 = _lag(zr, 1)
    zr_l2 = _lag(zr, 2)
    _add(r_sc, np.clip(np.abs(zr_l1), 0.0, 6.0))
    _add(r_sc, np.clip(np.abs(zr_l2), 0.0, 6.0))
    _add(r_sc, np.log(np.minimum(zr_l1 * zr_l1, 36.0) + 0.1))
    _add(r_sc, np.maximum(np.abs(zr_l1) - 2.5, 0.0))
    _add(r_sc, np.maximum(np.abs(_roll_sum_lag(zr, 6)) - 5.0, 0.0))
    vol = np.asarray(s.volume, dtype=np.float64)
    if np.isfinite(vol).any():
        lv = np.log(np.maximum(vol, 1e-9))
        lvr = lv - pd.Series(lv).rolling(bpd, min_periods=max(4, bpd // 24)).median().to_numpy()
        _add(r_sc, np.clip(_lag(lvr, 1), -4.0, 4.0))
    if has_f:
        _add(r_sc, np.clip(np.abs(_lag(zf, 1)), 0.0, 6.0))
    _add(r_sc, sin_tod)
    _add(r_sc, cos_tod)
    fr_r = fitting.fit(zr, nur, blk, loc_cols=r_loc, loc_signs=[0] * len(r_loc), scale_cols=r_sc, prior_n0=prior_n0)
    zr_res = fitting.adjusted_z(zr, fr_r)

    if not has_f:
        return zr_res, zf

    # Flow rivals: const + AR(3) zf + raw flow lags + flow HAR + diurnal; scale: flow vol HAR + |zf_l1|
    f_loc: list[tuple[np.ndarray, np.ndarray]] = [(idx_c, np.ones(idx_c.size, dtype=np.float64))]
    for k in (1, 2, 3):
        _add(f_loc, _lag(zf, k))
    f_raw = np.nan_to_num(np.asarray(s.f, dtype=np.float64), nan=0.0)
    fr_l1 = np.clip(_lag(f_raw, 1), -2.0, 2.0)
    _add(f_loc, fr_l1)
    _add(f_loc, np.sign(fr_l1) * np.maximum(np.abs(fr_l1) - 0.7, 0.0))
    _add(f_loc, np.clip(_roll_sum_lag(f_raw, 12), -12.0, 12.0))
    for w in (12, 48, 288):
        _add(f_loc, _roll_sum_lag(zf, w))
    _add(f_loc, sin_tod)
    _add(f_loc, cos_tod)
    f_sc: list[tuple[np.ndarray, np.ndarray]] = []
    for w in (12, 48, 288):
        _add(f_sc, _roll_logv_lag(zf, w))
    _add(f_sc, np.clip(np.abs(_lag(zf, 1)), 0.0, 6.0))
    fr_f = fitting.fit(zf, nuf, blk, loc_cols=f_loc, loc_signs=[0] * len(f_loc), scale_cols=f_sc, prior_n0=prior_n0)
    zf_res = fitting.adjusted_z(zf, fr_f)
    return zr_res, zf_res


def _fast_ep_gain_sum(
    z_t: np.ndarray,
    nu_t: np.ndarray,
    blk: np.ndarray,
    nblk: int,
    bars: np.ndarray,
    vals: np.ndarray,
    is_vol: bool,
    sgn: int,
    prior_n0: float,
    gmask: np.ndarray | None = None,
) -> float:
    """Exact prequential gain sum using direct _prequential on sorted unique episode bars."""
    if bars.size == 0:
        return 0.0
    nub = nu_t[bars]
    if prior_n0 > 0.0:
        vmed = float(np.median(nub))
        p0 = (prior_n0 * 2.0 * vmed / (vmed + 3.0)) if is_vol else (prior_n0 * (vmed + 1.0) / (vmed + 3.0))
        prec = np.array([max(p0, 1.0)], dtype=np.float64)
    else:
        prec = np.ones(1, dtype=np.float64)
    kl = 0 if is_vol else 1
    signs_arr = np.array([0 if is_vol else int(sgn)], dtype=np.int64)
    _, gains, _ = fitting._prequential(
        z_t[bars], nub, blk[bars], vals[:, None].copy(), kl, signs_arr, nblk, prec,
    )
    if gmask is not None:
        return float(gains[gmask[bars]].sum())
    return float(gains.sum())


def run_oov_v2(
    s: MarketStream,
    grids: dict,
    alpha_oov: float = 0.05,
    n_null: int = 249,
    seed: int = 202612,
    prior_n0: float = 30.0,
) -> dict:
    """Residual OOV 2.0: rival residualization, signed distillation, MDL penalty, whole-day shift gate."""
    import lightgbm as lgb

    bpd = _bpd(s)
    n = s.ts.size
    zr_raw = np.asarray(grids["r"]["z"], dtype=np.float64)
    nur = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    has_f = bool(s.has_flow and "f" in grids and np.isfinite(grids["f"]["z"]).any())
    zf_raw = np.asarray(grids["f"]["z"], dtype=np.float64) if has_f else np.full(n, np.nan)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0) if has_f else np.full(n, 5.0)

    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    nblk = max(1, int(blk.max()) + 1)

    zr, zf = _residualize_oov(s, zr_raw, nur, zf_raw, nuf, blk, has_f, prior_n0)
    lrv_r = fitting.lrv_ratios(fitting.screen_arrays(zr, nur), blk >= 0, WPOSTS)
    lrv_f = fitting.lrv_ratios(fitting.screen_arrays(zf, nuf), blk >= 0, WPOSTS) if has_f else {}

    F = build_features(s, zr, zf if has_f else None)
    ok = F.notna().all(axis=1).to_numpy()
    ntr = int(n * 2 / 3)
    smask = np.zeros(n, dtype=bool)
    warm = min(2 * bpd, max(10, n // 10))
    smask[warm:ntr] = True
    gmask = np.zeros(n, dtype=bool)
    gmask[ntr:] = True
    gix = np.flatnonzero(gmask)
    g_h1 = np.zeros(n, dtype=bool)
    g_h2 = np.zeros(n, dtype=bool)
    if gix.size:
        g_h1[gix[: gix.size // 2]] = True
        g_h2[gix[gix.size // 2 :]] = True

    # Four strictly causal proposal heads: 1-bar return (sharp bursts/reversals) + 6-bar
    # exponentially-weighted return/abs/flow (multi-bar drifts, cascades, and volatility bursts).
    targets = {
        "loc": np.r_[zr[1:], np.nan],
        "loc6": _exp_fwd_target(zr, w=FWD_W, decay=FWD_DECAY),
        "abs": _exp_fwd_target(np.abs(zr), w=FWD_W, decay=FWD_DECAY),
    }
    if has_f:
        targets["flow"] = _exp_fwd_target(zf, w=FWD_W, decay=FWD_DECAY)

    n_heads = len(targets)
    a_head = float(alpha_oov) / float(n_heads)
    l_struct_base = 1.0 + math.log2(max(2, F.shape[1]) * 2 * len(QS) * len(WPOSTS) * n_heads)
    sign_feats = [c for c in ("f0", "fr0", "z0", "sf6", "sz6") if c in F.columns]
    sign_pen = math.log2(max(2, len(sign_feats))) if sign_feats else 0.0
    sign_arrs = {c: np.sign(np.nan_to_num(F[c].to_numpy(dtype=np.float64), nan=0.0)) for c in sign_feats}
    heads_info = {}
    accepted_list = []

    for h_i, (name, y_raw) in enumerate(targets.items()):
        yc = np.clip(y_raw, -8.0, 8.0)
        gap = 1 if name == "loc" else FWD_W
        tr = np.flatnonzero((np.arange(n) < ntr - gap) & np.isfinite(yc) & ok)
        va = np.flatnonzero((np.arange(n) >= ntr) & np.isfinite(yc) & ok)
        if tr.size < 400 or va.size < 100:
            heads_info[name] = {"passed": False, "note": "insufficient data"}
            continue
        model = lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=seed + h_i, n_jobs=1, verbose=-1,
        )
        model.fit(F.iloc[tr], yc[tr])
        pred = model.predict(F.fillna(0.0))
        K_head = nulls.k_allowed(a_head, n_null)
        rho, p_rho = _circular_spearman_p(pred[va], yc[va], day_bars=bpd, n_null=n_null, seed=seed + 10 * h_i, k_stop=K_head)
        info = {"rho": float(rho), "p_rho": float(p_rho), "alpha_head": a_head, "passed": False}
        if not (rho > 0.0 and p_rho <= a_head):
            heads_info[name] = info
            continue

        # Build candidate (rule, mode_list) pairs on training 2/3 ONLY (top-K distinct features per tail).
        p_tr = np.where(ok, pred, np.nan)
        cand_groups: list[tuple[dict, list[tuple[str | None, int]]]] = []
        seen_r: set[tuple] = set()

        def _add_rules(rules: list[dict], modes: list[tuple[str | None, int]]) -> None:
            for r in rules:
                key = (r.get("depth", 1), r["feature"], r["side"], r["q"], r.get("feature2"), tuple(modes))
                if key not in seen_r:
                    seen_r.add(key)
                    cand_groups.append((r, modes))

        if name == "abs":
            excl_abs = ("az0", "az1", "az2", "rvr", "sz6", "sz24", "sz288", "dmin288", "dmax288", "dmin576", "dmax576")
            for q_top in (0.995, 0.99, 0.98):
                _add_rules(
                    _distill_rules_topk(
                        F, ok & (p_tr >= np.nanquantile(p_tr[smask], q_top)), smask,
                        exclude_cols=excl_abs, top_k=5, blk=blk, min_blocks=2,
                    ),
                    [(None, 0)],
                )
        else:
            for q_lo, q_hi in ((0.005, 0.995), (0.02, 0.98)):
                hi_q = np.nanquantile(p_tr[smask], q_hi)
                lo_q = np.nanquantile(p_tr[smask], q_lo)
                _add_rules(_distill_rules_topk(F, ok & (p_tr >= hi_q), smask, top_k=5, blk=blk, min_blocks=2), [(None, 1)])
                _add_rules(_distill_rules_topk(F, ok & (p_tr <= lo_q), smask, top_k=5, blk=blk, min_blocks=2), [(None, -1)])
            if sign_feats:
                sg_modes = [(sf, sg) for sf in sign_feats for sg in (1, -1)]
                for q_lo, q_hi in ((0.005, 0.995), (0.01, 0.99)):
                    hi_s = np.nanquantile(p_tr[smask], q_hi)
                    lo_s = np.nanquantile(p_tr[smask], q_lo)
                    _add_rules(
                        _distill_rules_topk(
                            F, ok & ((p_tr >= hi_s) | (p_tr <= lo_s)), smask,
                            allow_abs=True, top_k=5, blk=blk, min_blocks=2,
                        ),
                        sg_modes,
                    )

        if not cand_groups:
            info["note"] = "no distilled rule"
            heads_info[name] = info
            continue

        kernel = {"loc": "LOC", "loc6": "LOC", "abs": "VOL", "flow": "FLOW"}[name]
        is_vol = kernel == "VOL"
        z_t, nu_t = (zf, nuf) if kernel == "FLOW" else (zr, nur)
        z_ok = np.isfinite(z_t) & (blk >= 0)

        # Pick (rule, w_post, sign, sign_feat) maximizing LRV-adjusted penalized training prequential gain on smask
        best_tr = None
        for rule, modes in cand_groups:
            tick = _trigger_from_F(F, rule)
            depth_pen = math.log2(max(2, F.shape[1])) if rule.get("depth", 1) == 2 else 0.0
            abs_pen = math.log2(1.5) if int(rule.get("side", 1)) == 0 else 0.0
            for sf, sgn in modes:
                tk_s = tick.astype(np.float64) if sf is None else np.where(tick, sign_arrs[sf], 0.0)
                l_rule = l_struct_base + depth_pen + abs_pen + (sign_pen if sf is not None else 0.0)
                for wp in WPOSTS:
                    lrv_w = max(1.0, float((lrv_f if kernel == "FLOW" else lrv_r).get(("VOL" if is_vol else "LOC", wp), 1.0)))
                    bars_all, vals_all = _episode_from_signed_ticks(tk_s, wp)
                    keep = smask[bars_all] & z_ok[bars_all]
                    if int(keep.sum()) < 20:
                        continue
                    g_raw = _fast_ep_gain_sum(
                        z_t, nu_t, blk, nblk, bars_all[keep], vals_all[keep], is_vol, sgn, prior_n0,
                    )
                    g_adj = g_raw / lrv_w
                    g_pen = g_adj - 0.5 * l_rule
                    if best_tr is None or g_pen > best_tr["gain"]:
                        best_tr = {
                            "rule": rule, "w_post": int(wp), "sign": int(sgn), "sign_feat": sf,
                            "tk_s": tk_s, "raw_gain": float(g_adj), "lrv_w": lrv_w,
                            "l_struct": float(l_rule), "gain": float(g_pen),
                        }

        if best_tr is None:
            info["note"] = "no valid episode fit"
            heads_info[name] = info
            continue
        tr_floor = 6.0 if is_vol else 4.0
        if best_tr["raw_gain"] <= tr_floor:
            info.update({"G_tr": best_tr["raw_gain"], "tr_floor": tr_floor, "l_struct": best_tr["l_struct"],
                         "lrv": best_tr["lrv_w"], "rule": best_tr["rule"], "note": "tr gain <= tr_floor"})
            heads_info[name] = info
            continue

        # Verify distilled rule on the GATE window (last 1/3) with HAC LRV floor, 2-half stability, and whole-day shift null
        wp = best_tr["w_post"]
        sgn = best_tr["sign"]
        tk_s_obs = best_tr["tk_s"]
        l_rule = best_tr["l_struct"]
        lrv_w = best_tr["lrv_w"]
        rule = best_tr["rule"]
        sf = best_tr["sign_feat"]

        def _gate_gain(tks: np.ndarray, mask: np.ndarray = gmask) -> float:
            b_all, v_all = _episode_from_signed_ticks(tks, wp)
            keep = z_ok[b_all]
            if int(keep.sum()) < 5:
                return -1.0
            return _fast_ep_gain_sum(
                z_t, nu_t, blk, nblk, b_all[keep], v_all[keep], is_vol, sgn, prior_n0, gmask=mask,
            )

        g_gate_raw = _gate_gain(tk_s_obs, gmask)
        g_gate = g_gate_raw / lrv_w
        gate_floor = 4.0 if is_vol else 2.0
        if g_gate <= gate_floor:
            info.update({"G_gate": float(g_gate), "gate_floor": float(gate_floor), "l_struct": float(l_rule),
                         "lrv": float(lrv_w), "p_rule": 1.0, "rule": rule, "sign_feat": sf,
                         "note": "gate gain <= gate_floor"})
            heads_info[name] = info
            continue
        g_h1_v = _gate_gain(tk_s_obs, g_h1)
        g_h2_v = _gate_gain(tk_s_obs, g_h2)
        b_ep_obs, _ = _episode_from_signed_ticks(tk_s_obs, wp)
        n_ep_h1 = int(np.sum(g_h1[b_ep_obs])) if b_ep_obs.size else 0
        n_ep_h2 = int(np.sum(g_h2[b_ep_obs])) if b_ep_obs.size else 0
        halves_ok = (n_ep_h1 >= 5 and n_ep_h2 >= 5) and (
            min(g_h1_v, g_h2_v) > (-0.25 * g_gate if g_gate >= 6.0 else 0.0)
        )
        if not halves_ok:
            info.update({"G_gate": float(g_gate), "G_halves": [float(g_h1_v), float(g_h2_v)],
                         "n_ep_halves": [n_ep_h1, n_ep_h2],
                         "gate_floor": float(gate_floor), "l_struct": float(l_rule), "lrv": float(lrv_w),
                         "p_rule": 1.0, "rule": rule, "sign_feat": sf, "note": "unstable gate halves"})
            heads_info[name] = info
            continue

        rng_r = np.random.default_rng(seed + 100 + h_i)
        nd = max(2, n // max(1, bpd))
        lo_d, hi_d = min(7, max(1, nd // 6)), min(60, max(2, nd - max(1, nd // 6)))
        if hi_d <= lo_d:
            lo_d, hi_d = 1, max(2, nd - 1)
        ge_r = 0
        drawn_r = 0
        for _ in range(n_null):
            sh = int(rng_r.integers(lo_d, hi_d)) * max(1, bpd)
            drawn_r += 1
            if _gate_gain(np.roll(tk_s_obs, sh), gmask) >= g_gate_raw:
                ge_r += 1
                if ge_r > K_head:
                    break
        p_rule = (1.0 + float(ge_r)) / (1.0 + float(drawn_r))
        passed = bool(p_rule <= a_head)
        info.update({"G_gate": float(g_gate), "G_halves": [float(g_h1_v), float(g_h2_v)],
                     "gate_floor": float(gate_floor), "l_struct": float(l_rule), "lrv": float(lrv_w),
                     "p_rule": float(p_rule), "passed": passed, "rule": rule, "sign_feat": sf})
        heads_info[name] = info
        if passed:
            prog = {
                **rule, "w_post": wp, "kernel": kernel, "sign": sgn,
                "target": "f" if kernel == "FLOW" else "r",
                "l_struct": float(l_rule),
                "p_rho": float(p_rho), "p_rule": float(p_rule), "G_gate": float(g_gate),
            }
            if sf is not None:
                prog["sign_feat"] = sf
            b_ep, _ = _episode_from_signed_ticks(tk_s_obs, wp)
            accepted_list.append({"program": prog, "G_search": float(g_gate), "p": float(p_rule), "bars": b_ep})

    return {
        "accepted": bool(accepted_list),
        "accepted_list": accepted_list,
        "heads": heads_info,
        "gate_mode": "residual_shift_v2",
        "best": accepted_list[0]["program"] if accepted_list else None,
        "G": float(accepted_list[0]["G_search"]) if accepted_list else None,
    }

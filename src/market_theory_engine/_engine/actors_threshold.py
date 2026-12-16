# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false
"""Threshold actor family on flow/return streams: search, trigger null and filters.

Grid: the 5-minute bars of the coded array (pre-sample plus window), complete UTC days, 288 bars per day.
Trigger feature arrays are indexed by the predicted bar t: feat[t] uses bars t-w .. t-1 only, and is
undefined (NaN) unless every bar of that window is valid. Thresholds: for block b, exact quantiles (numpy
'linear' rule) of the feature values at all bars with block < b (pre-sample included). EVERYBAR crossing:
bar t ticks iff t is valid, feat[t] is beyond and feat[t-1] is defined and not beyond (same block-b
threshold), and no episode of this actor is active. Episode = tick bar plus the next w_post - 1 valid bars.
Kernels: PRICE(s) = column s in the return factor; FLOW(s) = column s in the flow factor plus the impact
column s in the return factor. Coefficients: MAP under N(0, 1) of the t log-likelihood of B*'s standardised
residual on past episode bars, refit at each block start (Newton with Fisher-scoring fallback, warm start,
cap 50, tolerance 1e-10). Sign consistency: a block whose fitted effect has the wrong sign contributes
nothing; for FLOW both the flow and the impact effect must have the declared sign. Flow clip: the running
sum of added flow (sigma_f * beta) over one episode stays within [-1, 1]. Gains are in bits; G = gain -
L_struct."""
import math

import numpy as np
from numba import njit, prange

FEATURES = ("drawdown", "cumflow", "rv")
WINDOWS = (6, 12, 48)
SIDES = ("upper", "lower")
QS = (0.90, 0.95, 0.99)
W_POST = (1, 3, 6)
KERNELS = ("FLOW+", "FLOW-", "PRICE+", "PRICE-")
LEVELS = (0.90, 0.95, 0.99, 0.10, 0.05, 0.01)        # level index: upper q -> 0..2, lower q -> 3..5 (1-q)
N_GRAMMAR_SB = 7_754_643                              # legal single actors of S-B (unit test (g))
L_STRUCT_SINGLE = 1.0 + math.log2(N_GRAMMAR_SB)


def triggers():
    """Canonical order of the 54 threshold triggers: (feature, w, side, q)."""
    return [(f, w, sd, q) for f in FEATURES for w in WINDOWS for sd in SIDES for q in QS]


# ---------------------------------------------------------------- trigger features

@njit(cache=True)
def _feat_drawdown(close, w):
    n = close.size
    out = np.full(n, np.nan)
    for t in range(w, n):
        ok = True
        mx = -1e300
        for j in range(t - w, t):
            c = close[j]
            if not np.isfinite(c):
                ok = False
                break
            if c > mx:
                mx = c
        if ok:
            out[t] = math.log(close[t - 1] / mx)
    return out


@njit(cache=True)
def _feat_sum(x, w, square):
    n = x.size
    out = np.full(n, np.nan)
    for t in range(w, n):
        s = 0.0
        ok = True
        for j in range(t - w, t):
            v = x[j]
            if not np.isfinite(v):
                ok = False
                break
            s += v * v if square else v
        if ok:
            out[t] = math.sqrt(s) if square else s
    return out


def compute_features(s):
    """dict (feature, w) -> array on the grid; feat[t] uses bars t-w .. t-1."""
    out = {}
    for w in WINDOWS:
        out[("drawdown", w)] = _feat_drawdown(np.asarray(s["close"], np.float64), w)
        out[("cumflow", w)] = _feat_sum(np.asarray(s["f"], np.float64), w, False)
        out[("rv", w)] = _feat_sum(np.asarray(s["r"], np.float64), w, True)
    return out


# ---------------------------------------------------------------- exact expanding block quantiles

def rank_table(v):
    """Global ranks of the finite values of v (ties broken by index) and the sorted values."""
    fin = np.flatnonzero(np.isfinite(v))
    order = fin[np.argsort(v[fin], kind="stable")]
    rank = np.full(v.size, -1, np.int64)
    rank[order] = np.arange(order.size)
    return rank, v[order].astype(np.float64)


@njit(cache=True)
def _bit_add(tree, i):
    i += 1
    while i < tree.size:
        tree[i] += 1
        i += i & (-i)


@njit(cache=True)
def _bit_kth(tree, k, logn):
    """index (0-based rank) of the k-th smallest inserted element, k 0-based."""
    pos = 0
    rem = k + 1
    step = 1 << logn
    while step > 0:
        nxt = pos + step
        if nxt < tree.size and tree[nxt] < rem:
            pos = nxt
            rem -= tree[nxt]
        step >>= 1
    return pos


@njit(cache=True)
def block_quantiles(rank, sorted_vals, blk, nblk, levels):
    """thr[b, l] = numpy-'linear' quantile at levels[l] of values at bars with blk < b (rank = -1 skipped).
    blk must be nondecreasing in time; pre-sample bars have blk = -1."""
    m = sorted_vals.size
    tree = np.zeros(m + 1, np.int64)
    logn = 0
    while (1 << (logn + 1)) <= m:
        logn += 1
    thr = np.full((nblk, levels.size), np.nan)
    cnt = 0
    t = 0
    n = rank.size
    for b in range(nblk):
        while t < n and blk[t] < b:
            if rank[t] >= 0:
                _bit_add(tree, rank[t])
                cnt += 1
            t += 1
        if cnt == 0:
            continue
        for li in range(levels.size):
            pos = levels[li] * (cnt - 1)
            lo = int(math.floor(pos))
            frac = pos - lo
            vlo = sorted_vals[_bit_kth(tree, lo, logn)]
            if frac > 0 and lo + 1 < cnt:
                vhi = sorted_vals[_bit_kth(tree, lo + 1, logn)]
                thr[b, li] = vlo + frac * (vhi - vlo)
            else:
                thr[b, li] = vlo
    return thr


# ---------------------------------------------------------------- episodes

@njit(cache=True)
def episodes(feat, thr_b, upper, blk, valid, w_post):
    """Episode bars (time order) and their episode ids for one EVERYBAR THRESHOLD actor."""
    n = feat.size
    bars = np.empty(n, np.int64)
    eid = np.empty(n, np.int64)
    nb = 0
    ne = 0
    remaining = 0
    for t in range(1, n):
        if remaining > 0:
            if valid[t]:
                bars[nb] = t
                eid[nb] = ne - 1
                nb += 1
                remaining -= 1
            continue
        if not valid[t]:
            continue
        b = blk[t]
        th = thr_b[b + 1] if b + 1 < thr_b.size else np.nan     # thr_b indexed by blk + 1 (pre-sample = 0)
        if not np.isfinite(th):
            continue
        x1 = feat[t]
        x0 = feat[t - 1]
        if not (np.isfinite(x1) and np.isfinite(x0)):
            continue
        if upper:
            now, before = x1 > th, x0 > th
        else:
            now, before = x1 < th, x0 < th
        if now and not before:
            bars[nb] = t
            eid[nb] = ne
            nb += 1
            ne += 1
            remaining = w_post - 1
    return bars[:nb], eid[:nb]


# ---------------------------------------------------------------- prequential MAP fit and gains

@njit(cache=True)
def _logt(u, nu):
    return -(nu + 1.0) / 2.0 * math.log1p(u * u / nu)          # constants cancel in gains


SERIES_K = 28          # terms of the series form of the score (error bound checked below)
SERIES_RHO = 0.5       # series used only while |beta| <= SERIES_RHO * sqrt(min nu); else the direct sum


@njit(cache=True)
def fit_blocks_series(zz, vv, bb, nblk):
    """Same MAP as fit_blocks, with the past-sum evaluated through the exact partial-fraction series
    psi(z - beta) = (nu + 1) * sum_m beta^m * Re[(z - i sqrt(nu))^-(m+1)]  (|beta| < |z - i sqrt(nu)|).
    Prefix sums of the series coefficients over entries make each Newton step O(K) instead of O(past).
    Truncation error per entry <= (nu+1) rho^(K+1) / (|w| (1 - rho)), rho = |beta| / |w| <= SERIES_RHO;
    outside that range the direct sum is used."""
    m = zz.size
    K = SERIES_K
    beta = np.zeros(nblk)
    if m == 0:
        return beta
    numin = 1e300
    for k in range(m):
        if vv[k] < numin:
            numin = vv[k]
    lim = SERIES_RHO * math.sqrt(numin)
    c = np.zeros(K)                      # running coefficient sums over entries already added
    fi = 1.0
    cur = 0.0
    p = 0
    for b in range(nblk):
        while p < m and bb[p] < b:
            a = math.sqrt(vv[p])
            w = complex(zz[p], -a)
            inv = 1.0 / w
            pw = inv
            for j in range(K):
                c[j] += (vv[p] + 1.0) * pw.real
                pw *= inv
            fi += (vv[p] + 1.0) / (vv[p] + 3.0)
            p += 1
        if p == 0:
            beta[b] = 0.0
            continue
        for _ in range(50):
            if abs(cur) > lim:
                break
            g = -cur
            h = -1.0
            bp = 1.0
            for j in range(K):
                g += c[j] * bp
                if j + 1 < K:
                    h += (j + 1) * c[j + 1] * bp
                bp *= cur
            step = g / (-h) if h < 0 else g / fi
            cur += step
            if abs(step) < 1e-12:
                break
        if abs(cur) > lim:                  # direct evaluation (exact) outside the series range
            for _ in range(50):
                g = -cur
                h = -1.0
                for k in range(p):
                    u = zz[k] - cur
                    nu = vv[k]
                    d = nu + u * u
                    g += (nu + 1.0) * u / d
                    h -= (nu + 1.0) * (nu - u * u) / (d * d)
                step = g / (-h) if h < 0 else g / fi
                cur += step
                if abs(step) < 1e-12:
                    break
        beta[b] = cur
    return beta


@njit(cache=True)
def _collect(bars, z, nu, blk):
    m = bars.size
    zz = np.empty(m)
    vv = np.empty(m)
    bb = np.empty(m, np.int64)
    ii = np.empty(m, np.int64)
    k = 0
    for j in range(m):
        t = bars[j]
        if np.isfinite(z[t]) and blk[t] >= 0:
            zz[k] = z[t]
            vv[k] = nu[t]
            bb[k] = blk[t]
            ii[k] = j
            k += 1
    return zz[:k], vv[:k], bb[:k], ii[:k]


@njit(cache=True)
def actor_gains(bars, eid, zf, nuf, sigf, zr, nur, blk, nblk):
    """Raw gains (bits, before L_struct) of FLOW+, FLOW-, PRICE+, PRICE- for one episode set."""
    inv = 1.0 / math.log(2.0)
    fz, fv, fb, fi = _collect(bars, zf, nuf, blk)
    rz, rv, rb, ri = _collect(bars, zr, nur, blk)
    bf = fit_blocks_series(fz, fv, fb, nblk)
    br = fit_blocks_series(rz, rv, rb, nblk)
    out = np.zeros(4)
    # r factor: PRICE+/- and the FLOW impact column
    for k in range(rz.size):
        b = rb[k]
        g = (_logt(rz[k] - br[b], rv[k]) - _logt(rz[k], rv[k])) * inv
        if br[b] > 0:
            out[2] += g
            if bf[b] > 0:
                out[0] += g
        elif br[b] < 0:
            out[3] += g
            if bf[b] < 0:
                out[1] += g
    # f factor with the episode clip on added flow (FLOW+ and FLOW- tracked separately)
    cum_p = 0.0
    cum_m = 0.0
    last_e = -1
    for k in range(fz.size):
        j = fi[k]
        e = eid[j]
        if e != last_e:
            cum_p = 0.0
            cum_m = 0.0
            last_e = e
        b = fb[k]
        t = bars[j]
        if bf[b] > 0 and br[b] > 0:
            add = sigf[t] * bf[b]
            add = min(add, 1.0 - cum_p)
            cum_p += add
            eta = add / sigf[t]
            out[0] += (_logt(fz[k] - eta, fv[k]) - _logt(fz[k], fv[k])) * inv
        elif bf[b] < 0 and br[b] < 0:
            add = sigf[t] * bf[b]
            add = max(add, -1.0 - cum_m)
            cum_m += add
            eta = add / sigf[t]
            out[1] += (_logt(fz[k] - eta, fv[k]) - _logt(fz[k], fv[k])) * inv
    return out


# ---------------------------------------------------------------- family search

@njit(cache=True, parallel=True)
def _search(feats, thr, trig_feat, trig_lvl, trig_upper, wposts, zf, nuf, sigf, zr, nur, blk, valid, nblk):
    ntr = trig_feat.size
    nw = wposts.size
    res = np.zeros((ntr * nw, 4))
    for c in prange(ntr * nw):
        i = c // nw
        wpi = c % nw
        fi = trig_feat[i]
        thr_b = np.empty(nblk + 1)
        thr_b[0] = np.nan                                  # pre-sample bars never tick (no past quantile)
        for b in range(nblk):
            thr_b[b + 1] = thr[fi, b, trig_lvl[i]]
        bars, eid = episodes(feats[fi], thr_b, trig_upper[i], blk, valid, wposts[wpi])
        res[c] = actor_gains(bars, eid, zf, nuf, sigf, zr, nur, blk, nblk)
    return res


class Context:
    """Everything fixed for one stream and one fitted B*: grid arrays, features, ranks."""

    def __init__(self, s, bstar):
        blk0 = np.asarray(s["block"], np.int64)
        self.blk = np.where(s["presample"], -1, blk0 - blk0[~s["presample"]].min()).astype(np.int64)
        self.nblk = int(self.blk.max()) + 1
        self.valid = np.asarray(s["valid"], np.bool_)
        self.n = self.blk.size
        assert self.n % 288 == 0, "grid must be complete UTC days"
        self.zf, self.nuf, self.sigf = (np.asarray(bstar["f"][k], np.float64) for k in ("z", "nu", "sig"))
        self.zr, self.nur = (np.asarray(bstar["r"][k], np.float64) for k in ("z", "nu"))
        feats = compute_features(s)
        self.feat_keys = [(f, w) for f in FEATURES for w in WINDOWS]
        self.feats = np.stack([feats[k] for k in self.feat_keys])
        self.ranks, self.sorted_vals = [], []
        for k in range(len(self.feat_keys)):
            rk, sv = rank_table(self.feats[k])
            self.ranks.append(rk)
            self.sorted_vals.append(sv)
        trg = triggers()
        self.trig_feat = np.array([self.feat_keys.index((f, w)) for (f, w, sd, q) in trg], np.int64)
        self.trig_lvl = np.array([QS.index(q) if sd == "upper" else 3 + QS.index(q) for (f, w, sd, q) in trg], np.int64)
        self.trig_upper = np.array([sd == "upper" for (f, w, sd, q) in trg], np.bool_)
        self.wposts = np.array(W_POST, np.int64)
        self.levels = np.array(LEVELS, np.float64)

    def thresholds(self, feats, ranks):
        thr = np.empty((len(self.feat_keys), self.nblk, self.levels.size))
        for k in range(len(self.feat_keys)):
            thr[k] = block_quantiles(ranks[k], self.sorted_vals[k], self.blk, self.nblk, self.levels)
        return thr

    def search(self, src=None):
        """Raw gains (bits, before L_struct) of all 648 actors, canonical order. src = P-trig bar mapping."""
        if src is None:
            feats, ranks = self.feats, self.ranks
        else:
            feats = np.where(src[None, :] >= 0, self.feats[:, np.maximum(src, 0)], np.nan)
            ranks = [np.where(src >= 0, rk[np.maximum(src, 0)], -1) for rk in self.ranks]
            ranks = [np.where(np.isfinite(feats[k]), ranks[k], -1) for k in range(len(ranks))]
        thr = self.thresholds(feats, ranks)
        res = _search(feats, thr, self.trig_feat, self.trig_lvl, self.trig_upper, self.wposts,
                      self.zf, self.nuf, self.sigf, self.zr, self.nur, self.blk, self.valid, self.nblk)
        # res rows: trigger-major, w_post-minor; columns KERNELS order -> canonical (trigger, kernel, w_post)
        ntr, nw = self.trig_feat.size, self.wposts.size
        g = res.reshape(ntr, nw, 4).transpose(0, 2, 1).reshape(-1)
        return g - L_STRUCT_SINGLE


def ptrig_map(n_bars, shift_days):
    """P-trig source bar for every target bar: same position, day d - s, circular over the array's days."""
    nd = n_bars // 288
    d = np.arange(n_bars) // 288
    i = np.arange(n_bars) % 288
    return ((d - shift_days) % nd) * 288 + i

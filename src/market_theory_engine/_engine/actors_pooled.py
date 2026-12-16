# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false
"""Pooled threshold-actor family: one shared actor across pre-listed perpetual futures.

Each market i has its own flow/return stream, its own baseline model B*, its own trigger features and past
quantiles. Blocks are calendar ISO weeks on one absolute scale shared by all markets (pre-sample = -1). For
one actor the episode bars of all markets are pooled, sorted by block, and one coefficient per kernel column
is fitted (MAP, N(0,1), refit at each block start on all markets' past episodes). Structure is paid once
(L_struct = 1 + log2 N). Family = EVERYBAR x THRESHOLD(drawdown | cumflow | rv; w 6/12/48; side upper/lower;
rarity level k) x {FLOW(+), FLOW(-), PRICE(+), PRICE(-)} x w_post {3, 12, 48} = 648 actors.

Rarity: level k quantile q_k = 1 - lambda_k / 105,120 bars per year, lambda_k = 1.75 x {1, 10, 100} events
per year (1.75 = seven documented BTC cascades over four years, Garcia Seuma 2607.27070, applied per
instrument as a stated assumption; x10 and x100 are analyst-chosen stress levels).

Absorption: FLOW(s) is active in a block if its fitted FLOW effect has sign s; its price column is fitted
and used with free sign (absorbed or squeezed forced selling). PRICE(s): sign-consistency rule. The flow of
one episode is clipped so the running sum of added flow stays within [-1, 1]. Trigger null: one whole-day
shift s per replicate, applied to every market."""
import math

import numpy as np
from numba import njit

from . import actors_threshold

FEATURES = ("drawdown", "cumflow", "rv")
WINDOWS = (6, 12, 48)
SIDES = ("upper", "lower")
LAMBDAS = (1.75, 17.5, 175.0)
QS = tuple(1.0 - lam / 105_120.0 for lam in LAMBDAS)
LEVELS = QS + tuple(1.0 - q for q in QS)
W_POST = (3, 12, 48)
KERNELS = ("FLOW+", "FLOW-", "PRICE+", "PRICE-")
L_STRUCT_SINGLE = actors_threshold.L_STRUCT_SINGLE
INV2 = 1.0 / math.log(2.0)


def triggers():
    return [(f, w, sd, k) for f in FEATURES for w in WINDOWS for sd in SIDES for k in range(len(QS))]


def actors():
    return [(f, w, sd, k, ker, wp) for (f, w, sd, k) in triggers() for ker in KERNELS for wp in W_POST]


def abs_week(ts):
    iso = ts.isocalendar()
    return ((iso["year"].to_numpy().astype(np.int64) - 2019) * 53 + iso["week"].to_numpy().astype(np.int64))


@njit(cache=True)
def _pooled_gains(fz, fv, fb, fsig, feid, rz, rv, rb, nblk):
    """Entries sorted by block. Returns raw gains of FLOW+, FLOW-, PRICE+, PRICE- (absorbed FLOW rule)."""
    bf = actors_threshold.fit_blocks_series(fz, fv, fb, nblk)
    br = actors_threshold.fit_blocks_series(rz, rv, rb, nblk)
    out = np.zeros(4)
    for k in range(rz.size):
        b = rb[k]
        g = (actors_threshold._logt(rz[k] - br[b], rv[k]) - actors_threshold._logt(rz[k], rv[k])) * INV2
        if br[b] > 0:
            out[2] += g
        elif br[b] < 0:
            out[3] += g
        if bf[b] > 0:
            out[0] += g                      # free-sign price column of FLOW(+)
        elif bf[b] < 0:
            out[1] += g                      # free-sign price column of FLOW(-)
    cum = 0.0
    last = -1
    for k in range(fz.size):
        e = feid[k]
        if e != last:
            cum = 0.0
            last = e
        b = fb[k]
        if bf[b] == 0.0:
            continue
        add = fsig[k] * bf[b]
        if bf[b] > 0:
            add = min(add, 1.0 - cum)
        else:
            add = max(add, -1.0 - cum)
        cum += add
        eta = add / fsig[k]
        g = (actors_threshold._logt(fz[k] - eta, fv[k]) - actors_threshold._logt(fz[k], fv[k])) * INV2
        if bf[b] > 0:
            out[0] += g
        else:
            out[1] += g
    return out


class PoolContext:
    def __init__(self, members):
        """members: list of (name, s, bstar) with bstar as for actors_perp.Context."""
        self.members = []
        aw = [abs_week(s["ts"]) for _, s, _ in members]
        gmin = min(int(w[~np.asarray(s["presample"])].min()) for w, (_, s, _) in zip(aw, members))
        for (name, s, b), w in zip(members, aw):
            ctx = actors_threshold.Context(s, b)
            ctx.blk = np.where(s["presample"], -1, w - gmin).astype(np.int64)
            ctx.levels = np.array(LEVELS, np.float64)
            self.members.append((name, ctx))
        self.nblk = max(int(c.blk.max()) for _, c in self.members) + 1
        for _, c in self.members:
            c.nblk = self.nblk

    def _thresholds(self, c, src):
        if src is None:
            feats, ranks = c.feats, c.ranks
        else:
            feats = c.feats[:, src]
            ranks = [np.where(np.isfinite(feats[k]), c.ranks[k][src], -1) for k in range(len(c.ranks))]
        thr = np.empty((len(c.feat_keys), self.nblk, len(LEVELS)))
        for k in range(len(c.feat_keys)):
            thr[k] = actors_threshold.block_quantiles(ranks[k], c.sorted_vals[k], c.blk, self.nblk, np.array(LEVELS))
        return feats, thr

    def search(self, shift_days=None):
        """Gains minus L_struct of the 648 actors (canonical order); shift_days = P-trig shift for all perps."""
        prepared = []
        for _, c in self.members:
            src = None if shift_days is None else actors_threshold.ptrig_map(c.n, int(shift_days))
            prepared.append((c,) + self._thresholds(c, src))
        out = []
        for (f, w, sd, k) in triggers():
            fi = actors_threshold.FEATURES.index(f) * len(actors_threshold.WINDOWS) + actors_threshold.WINDOWS.index(w)
            lvl = k if sd == "upper" else len(QS) + k
            for wp in W_POST:
                parts = {key: [] for key in ("fz", "fv", "fb", "fs", "fe", "rz", "rv", "rb")}
                eoff = 0
                for c, feats, thr in prepared:
                    thr_b = np.r_[np.nan, thr[fi, :, lvl]]
                    bars, eid = actors_threshold.episodes(feats[fi], thr_b, sd == "upper", c.blk, c.valid, wp)
                    fz, fv, fb, fidx = actors_threshold._collect(bars, c.zf, c.nuf, c.blk)
                    rz, rv, rb, _ = actors_threshold._collect(bars, c.zr, c.nur, c.blk)
                    parts["fz"].append(fz); parts["fv"].append(fv); parts["fb"].append(fb)
                    parts["fs"].append(c.sigf[bars[fidx]]); parts["fe"].append(eid[fidx] + eoff)
                    parts["rz"].append(rz); parts["rv"].append(rv); parts["rb"].append(rb)
                    eoff += int(eid.max()) + 1 if eid.size else 0
                cat = {key: np.concatenate(v) if v else np.zeros(0) for key, v in parts.items()}
                of = np.argsort(cat["fb"], kind="stable")
                orr = np.argsort(cat["rb"], kind="stable")
                g = _pooled_gains(cat["fz"][of], cat["fv"][of], cat["fb"][of].astype(np.int64), cat["fs"][of],
                                  cat["fe"][of].astype(np.int64), cat["rz"][orr], cat["rv"][orr],
                                  cat["rb"][orr].astype(np.int64), self.nblk)
                out.append(g)
        g = np.array(out).reshape(len(triggers()), len(W_POST), 4).transpose(0, 2, 1).reshape(-1)
        return g - L_STRUCT_SINGLE

    def n_events(self):
        """Episode counts per trigger (w_post = 3) and perp on the observed data (descriptive)."""
        res = {}
        for name, c in self.members:
            feats, thr = self._thresholds(c, None)
            for (f, w, sd, k) in triggers():
                if sd != "lower" or f == "rv":
                    continue
                fi = actors_threshold.FEATURES.index(f) * len(actors_threshold.WINDOWS) + actors_threshold.WINDOWS.index(w)
                bars, eid = actors_threshold.episodes(feats[fi], np.r_[np.nan, thr[fi, :, len(QS) + k]], False, c.blk, c.valid, 3)
                res.setdefault(f"{f}{w}_lower_k{k}", {})[name] = int(eid.max() + 1) if eid.size else 0
        return res

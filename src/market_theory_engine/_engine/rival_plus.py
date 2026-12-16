"""Tail-resolving information-matched rival R+(phi).

R(phi) (rival) has ONE coefficient for the whole top or bottom decile of phi, but threshold actors fire much deeper
in the tail (levels: 1.75 / 17.5 / 175 events per coin-year, i.e. quantiles 1.7e-5 .. 1.7e-3). A purely linear
persistence process then hands an actor positive I from tail extrapolation alone. R+(phi), for every factor the actor
touches, adds:
  - FINER BINS: past-only quantile edges at every decile AND at every rarity level of the family (both sides), so the
    rival has the same tail information as the actor (16 bins; one location + one log-scale coefficient per bin);
  - a LINEAR term in phi inside every bin (location column phi * 1[bin k]; with the bin intercepts this is a
    piecewise-linear function of phi - a superset of the continuous hinge spline);
  - HAR-style flow lags: location columns = past sums of the standardised flow z_f over 12, 48, 288, 864 bars (the
    path_rival definition, reused; not added twice).
Fitted with the R(phi) fitter (rival._prequential_binned; continuous rival columns ride in the column slot, free sign).
I+ = L(B* + R+) - L(B* + R+ + a) in bits. Structure cost of R+ = that of R(phi) (the same feature choice)."""
import numpy as np

from . import actors_threshold
from . import actors_pooled

from . import rival

HAR = (12, 48, 288, 864)


def plus_bins(feat, blk, nblk, levels):
    """Bin id per bar from past-only quantile edges at the deciles and at every family level (both tails)."""
    feat = np.asarray(feat, np.float64)
    lv = np.unique(np.r_[np.arange(1, 10) / 10, levels, 1.0 - np.asarray(levels)])
    lv = lv[(lv > 0) & (lv < 1)]
    out = np.full(feat.size, -1, np.int64)
    bs = np.asarray(blk)
    order = np.argsort(bs, kind="stable")
    srt = bs[order]
    past, start = [], 0
    for b in range(nblk):
        while start < order.size and srt[start] < b:
            v = feat[order[start]]
            if np.isfinite(v):
                past.append(v)
            start += 1
        if len(past) < 1000:
            continue
        cuts = np.quantile(np.asarray(past), lv)
        sel = np.flatnonzero(bs == b)
        x = feat[sel]
        ok = np.isfinite(x)
        out[sel[ok]] = np.searchsorted(cuts, x[ok], side="right")
    return out, lv.size + 1


def rival_cols(c, phi, bins, nbin):
    cols = []
    for k in range(nbin):
        idx = np.flatnonzero((bins == k) & np.isfinite(phi))
        cols.append(("loc", idx, phi[idx], 0))
    zf = np.where(np.isfinite(c.zf), c.zf, np.nan)
    for w in HAR:
        s = actors_threshold._feat_sum(zf, w, False)
        idx = np.flatnonzero(np.isfinite(s) & (c.blk >= 0))
        cols.append(("loc", idx, s[idx], 0))
    return cols


def i_plus(pc, fi, per_factor, l_struct_actor, l_struct_rival, levels=actors_pooled.QS):
    """per_factor as for rival.h_and_i (members with bins + actor cols). Returns R and R+ comparisons."""
    lev = [1.0 - q for q in levels]
    extra = []
    for _, c in pc.members:
        phi = np.asarray(c.feats[fi], np.float64)
        b, nb = plus_bins(phi, c.blk, pc.nblk, lev)
        extra.append((b, nb, rival_cols(c, phi, b, nb)))
    gR = gRA = 0.0
    for fac, (members, signs) in per_factor.items():
        nbin = extra[0][1]
        mR, mRA = [], []
        for m, (b, _, rc) in zip(members, extra, strict=True):
            mR.append(dict(m, bins=b, cols=rc))
            mRA.append(dict(m, bins=b, cols=rc + list(m["cols"])))
        n_rc = len(extra[0][2])
        a_signs = list(signs)
        gR += _gain(mR, [0] * n_rc, pc.nblk, nbin)
        gRA += _gain(mRA, [0] * n_rc + a_signs, pc.nblk, nbin)
    return {"gain_Rplus": gR, "gain_Rplus_plus_a": gRA, "I_plus": gRA - gR - l_struct_actor,
            "L_struct_a": l_struct_actor, "L_struct_R": l_struct_rival}


def _gain(members, signs, nblk, nbin):
    Z, V, B, K, X, kl = rival.prepare(members, None)
    sg = np.zeros(X.shape[1], np.int64)
    sg[:kl] = np.asarray(signs[:kl], np.int64)
    g, _ = rival._prequential_binned(Z, V, B, K, nbin, X, kl, sg, nblk, True)
    return float(g.sum())

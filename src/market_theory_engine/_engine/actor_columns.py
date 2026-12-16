"""Design columns for single-actor fits.

Each function returns a candidate {"name", "cols": {factor: [(kind, idx, values, sign)]}}.

Threshold actors (family B):
  Episode bars come from actors_perp.actor_episodes. PRICE(s): the return factor, a unit location column with
  sign s. FLOW(s): the flow factor with sign s, plus a unit location column on returns with the same sign s:
  FLOW(s) counts flow and price only in blocks where both fitted coefficients have sign s (the free-sign
  price column belongs to the pooled B2 rule, not to this family). Two details of the single-actor code are
  not repeated in the joint fit: the per-episode flow clip and joint gating across factors (here each column
  is dropped on its own sign only). Single-actor FLOW gains can therefore differ from the reference code;
  both are reported.

Clock families (actors_clock on return-only streams; actors_daily DailyContext for futures and pooled FX
streams): a tick is a valid scored bar of the clock; an episode is the tick and the next w_post - 1 valid
bars (entries need a finite z and block >= 0). PRICE(s) is a unit location column with sign s; REVERSAL(w)
is minus the sum of the w raw returns before the tick, and the entry is dropped unless all w are coded; VOL
is a unit log-scale column (actors_daily only). Single-actor gains match the reference implementation exactly."""
import numpy as np

from . import actors_clock


def _prefix(rraw):
    fin = np.isfinite(rraw)
    cs = np.r_[0.0, np.cumsum(np.where(fin, rraw, 0.0))]
    cn = np.r_[0, np.cumsum(fin)].astype(np.int64)
    return cs, cn


def _clock_cols(ticks, valid, n, wpost, kernel, cs, cn):
    bars, tk = actors_clock._episode_bars(np.asarray(ticks, np.int64), valid, int(wpost), n)
    if kernel.startswith("PRICE"):
        return [("loc", bars, np.ones(bars.size), 1 if kernel.endswith("+") else -1)]
    if kernel == "VOL":
        return [("scale", bars, np.ones(bars.size), 0)]
    w = int(kernel[len("REVERSAL"):])
    x = np.array([actors_clock._reversal(cs, cn, int(t), w) for t in tk])
    ok = np.isfinite(x)
    return [("loc", bars[ok], x[ok], 0)]


def daily_candidates(dctx, actor_list):
    """actors_daily actors (clock name, kernel, w_post) on a DailyContext (NQ ladder, pooled FX)."""
    cs, cn = _prefix(dctx.r)
    idx = {nm: i for i, nm in enumerate(dctx.names)}
    out = []
    for (clock, kernel, wp) in actor_list:
        i = idx[clock]
        ticks = dctx.ticks[dctx.tick_ptr[i]:dctx.tick_ptr[i + 1]]
        out.append({"name": [clock, kernel, int(wp)],
                    "cols": {"r": _clock_cols(ticks, dctx.valid, dctx.n, wp, kernel, cs, cn)}})
    return out

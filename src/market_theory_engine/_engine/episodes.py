"""Episode bars of an accepted world-pipeline program on the FULL world, and the timing
overlap test against planted windows.

episode_bars(s, grids, accepted) -> sorted unique bar indices (5-min grid of pipeline.load_world):
  CLOCK-*    the clock's ticks (daily clock, or weekday x time clock 'Ddd@HH:MM') + the next w_post - 1 VALID bars
             (actors_clock._episode_bars, as the engine's columns);
  PERIODIC   ticks every period_bars at phase_bar, + w_post bars (as confirm_window.periodic_test);
  STATE-X    crossings of the state's past-only quantile threshold, one episode at a time, + w_post bars (as
             confirm_window.statex_test);
  FLOW-STATE the episode bars of the threshold actor (pipeline._per_factor).
overlap_test(E, windows, n) -> share O = |E inside windows| / |E| and a placebo p: E shifted circularly by u_j bars,
  j = 0..98, u_j = default_rng(93,000,000 + j).integers(288, n - 288), redrawn (same generator) while u_j mod 288 is
  within 12 bars of a whole day; p = (1 + #{O_j >= O}) / 100. PASS iff p <= 0.05.
planted_mask(n, ts, events, after=12): bar mask of planted windows [start, start + length + after bars) - 'after' = 12
  bars (1 h) of response tolerance after each window's end; an event without a length is 1 bar long."""
import numpy as np

from . import actors_clock
from . import actors_daily

from . import family_periodic_state
from . import pipeline

N_PLACEBO, SEED0, TOL_DAY, AFTER, P_PASS = 99, 93_000_000, 12, 12, 0.05


def episode_bars(s, grids, x):
    fam = x["family"]
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    if fam.startswith("CLOCK"):
        name, _, wp = x["actor"]
        clocks = actors_daily.daily_clocks(s)
        if "@" in name:
            clocks = clocks + pipeline.cond_clocks(s, actors_daily.daily_clocks(s), (name.split("@")[0],))
        ctx = actors_daily.DailyContext(s, base_r, clocks)
        i = ctx.names.index(name)
        ticks = ctx.ticks[ctx.tick_ptr[i]:ctx.tick_ptr[i + 1]]
        bars, _ = actors_clock._episode_bars(np.asarray(ticks, np.int64), ctx.valid, int(wp), ctx.n)
        return np.unique(bars)
    ctx = actors_daily.DailyContext(s, base_r, actors_daily.daily_clocks(s))
    n = ctx.z.size
    if fam == "PERIODIC":
        ok = ctx.scored & np.isfinite(ctx.z)
        ticks = np.flatnonzero((np.arange(n) % int(x["period_bars"]) == int(x["phase_bar"])) & ok)
        return np.unique(family_periodic_state._episode_bars(ticks, ctx.valid & ok, int(x["w_post"]), n))
    if fam == "STATE-X":
        p = x["program"]
        zf = np.asarray(grids["f"]["z"], float)
        v = family_periodic_state.state_value(s, ctx.z, zf, p["state"])     # also DD_ / INVD_ states
        ticks = family_periodic_state._crossings(v, ctx.blk, ctx.nblk, float(p["level"]), p["side"] == "upper", ctx.valid)
        keep, last = [], -1
        for t in ticks:
            if t > last:
                keep.append(t)
                last = t + int(p["w_post"])
        return np.unique(family_periodic_state._episode_bars(np.asarray(keep, np.int64), ctx.valid, int(p["w_post"]), n))
    if fam == "FLOW-STATE":
        bstar = {"f": {k: grids["f"][k] for k in ("z", "nu", "sig")}, "r": {k: grids["r"][k] for k in ("z", "nu")}}
        pipeline._Pool.need_bars = int(pipeline.CFG.get("flow_min_hist_days", pipeline.CFG["min_hist_days"])) * 288
        pc = pipeline._Pool([(s["instrument"], s, bstar)])
        pf, _ = pipeline._per_factor(pc, tuple(x["program"] if "program" in x else x["best"]))
        return np.unique(pf["r"][0][0]["cols"][0][1])
    raise ValueError(f"family {fam}")

"""DATED (dated / calendar-conditioned clock programs).

Program = (day_set, clock_bin, zone, w_post): day_set is a NAMED set of calendar dates
(FIRST_FRIDAY = first Friday of each month; LAST_BUSINESS_DAY = last Mon-Fri day of each
month; DATED_COL = dates carrying the declared world column `caldays`, a 0/1 flag per bar,
when that column is present), clock_bin is a 5-minute time-of-day bin (0..287) in `zone`
(UTC / NY / LON, DST-aware local time, dates in that zone's local calendar), w_post in
{6, 12, 24, 48}.  The tick is the bar whose time-of-day bin equals clock_bin and whose
local date is in day_set; the response is the w_post bars t+1 .. t+w_post after the tick
(episodes de-duplicated), scored as one unsigned location column on the return residual.

Day sets are pure functions of dates (or of the declared `caldays` column) - never of
returns.  SCREEN: the score/information approximation summed over the episode bars of every
program (score^2 / (2 info) / ln2 - 0.5 log2(1 + info)), minus the structure charge
1 + log2(#programs).  EXACT: the best program refitted with fitting.fit (prequential gain
over the empty base, minus the same charge). Acceptance (the engine rule): screen > tau AND
screen > 0 AND exact > 0.

NULL (P_DATE): the clock bins stay fixed and the set of DAYS carrying the day-set flag is
rolled by a whole number of local days (7..60 days, the same roll for every zone/day-set
in a draw), and the whole search is re-run.  A pure daily-clock effect at the same bin
survives the roll (the shifted days still sample that bin), so tau prices it in; only a
response genuinely tied to the named dates beats it."""
import math

import numpy as np
import pandas as pd

from . import fitting
from . import family_periodic_state

WS = (6, 12, 24, 48)
ZONES_LIST = ("UTC", "NY", "LON")
ZONES_TZ = {"UTC": "UTC", "NY": "America/New_York", "LON": "Europe/London"}
DAYSETS_BASE = ("FIRST_FRIDAY", "LAST_BUSINESS_DAY")
MIN_TICKS = 3
DAY = 288


def _zone_data(s, zone):
    """Local tod bins, local-day index per bar, and the per-local-date day-set flags of one zone."""
    ts = pd.DatetimeIndex(s["ts"])
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    loc = ts.tz_convert(ZONES_TZ[zone])
    tod = np.asarray(loc.hour * 12 + loc.minute // 5, np.int64)
    local_dates = loc.tz_localize(None).normalize()
    uniq, day_idx = np.unique(np.asarray(local_dates.values), return_inverse=True)
    day_idx = np.asarray(day_idx).reshape(-1).astype(np.int64)
    dates = pd.DatetimeIndex(uniq)
    dow = np.asarray(dates.dayofweek)
    dom = np.asarray(dates.day)
    flags = {"FIRST_FRIDAY": (dow == 4) & (dom <= 7)}
    last_bd = np.zeros(dates.size, bool)
    years, months = np.asarray(dates.year), np.asarray(dates.month)
    for y, m in sorted(set(zip(years.tolist(), months.tolist()))):
        d = pd.Timestamp(int(y), int(m), 1) + pd.offsets.MonthEnd(0)
        while d.dayofweek >= 5:
            d -= pd.Timedelta(days=1)
        last_bd |= (years == y) & (months == m) & np.asarray(dates == d)
    flags["LAST_BUSINESS_DAY"] = last_bd
    cal = s.get("caldays") if isinstance(s, dict) else None
    if cal is not None:
        cal = np.asarray(cal, float)
        if cal.size == tod.size:
            hit = np.bincount(day_idx, weights=np.where(np.isfinite(cal) & (cal > 0.5), 1.0, 0.0),
                              minlength=dates.size)
            flags["DATED_COL"] = hit > 0
    return {"tod": tod, "dates": dates, "day_idx": day_idx, "flags": flags}


def _daysets(zones):
    out = list(DAYSETS_BASE)
    if all("DATED_COL" in z["flags"] for z in zones.values()):
        out.append("DATED_COL")
    return out


def n_programs(n_daysets=3):
    return len(ZONES_LIST) * DAY * len(WS) * int(n_daysets)


def _episode_bars_from(zd, prog, shift_days=0):
    ds = prog.get("day_set") or prog.get("dayset")
    flags = zd["flags"].get(ds)
    tod = zd["tod"]
    if flags is None or tod.size == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    if shift_days:
        flags = np.roll(flags, int(shift_days))
    dayflag = flags[zd["day_idx"]]
    ticks = np.flatnonzero((tod == int(prog["clock_bin"])) & dayflag)
    w = int(prog["w_post"])
    n = tod.size
    parts = [np.arange(t + 1, min(n, t + w + 1), dtype=np.int64) for t in ticks if t + 1 < n]
    bars = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    return bars, ticks


def episode_bars(s, prog, shift_days=0):
    return _episode_bars_from(_zone_data(s, prog.get("zone", "UTC")), prog, shift_days)[0]


def _prep(s, z, nu, blk, valid):
    A = family_periodic_state.screen_arrays(z, nu)
    ok_resp = A["ok"] & (blk >= 0)
    cpsi = np.r_[0.0, np.cumsum(np.where(ok_resp, A["psi"], 0.0))]
    cinf = np.r_[0.0, np.cumsum(np.where(ok_resp, A["inf"], 0.0))]
    n = np.asarray(z).size
    ar = np.arange(n)
    ps, inf = {}, {}
    for w in WS:
        hi = np.minimum(ar + w + 1, n)
        ps[w] = cpsi[hi] - cpsi[ar + 1]
        inf[w] = cinf[hi] - cinf[ar + 1]
    zones = {zn: _zone_data(s, zn) for zn in ZONES_LIST}
    return {"ps": ps, "inf": inf, "zones": zones, "daysets": _daysets(zones),
            "ok_slot": np.asarray(valid, bool) & (blk >= 0)}


def _best(P, l_struct, shift_days=0):
    top = (-np.inf, None)
    for zone in ZONES_LIST:
        zd = P["zones"][zone]
        tod = zd["tod"]
        for ds in P["daysets"]:
            flags = zd["flags"][ds]
            if shift_days:
                flags = np.roll(flags, int(shift_days))
            tick_all = np.flatnonzero(P["ok_slot"] & flags[zd["day_idx"]])
            if tick_all.size == 0:
                continue
            tod_tick = tod[tick_all]
            cnt = np.bincount(tod_tick, minlength=DAY).astype(float)
            for w in WS:
                score = np.bincount(tod_tick, weights=P["ps"][w][tick_all], minlength=DAY)
                info = np.bincount(tod_tick, weights=P["inf"][w][tick_all], minlength=DAY)
                gain = np.full(DAY, -np.inf)
                elig = (info > 0) & (cnt >= MIN_TICKS)
                if np.any(elig):
                    gain[elig] = (score[elig] ** 2 / (2.0 * info[elig]) / math.log(2.0)
                                  - 0.5 * np.log2(1.0 + info[elig]) - l_struct)
                j = int(np.argmax(gain))
                if gain[j] > top[0]:
                    top = (float(gain[j]), {"day_set": ds, "clock_bin": int(j), "zone": zone,
                                            "slot": f"{j // 12:02d}:{(j % 12) * 5:02d}", "w_post": int(w),
                                            "n_ticks": int(cnt[j])})
    return top


def exact(prog, s, z, nu, blk, l_struct, shift_days=0):
    if prog is None:
        return None
    bars = episode_bars(s, prog, shift_days)
    if bars.size == 0:
        return -float(l_struct)
    fr = fitting.fit(z, nu, blk, loc_cols=[(bars, np.ones(bars.size))], loc_signs=[0])
    return float(fr.total - l_struct)


def dated_family(s, zr, nur, blk, valid, cfg):
    from . import sequential_null
    nur = np.where(np.isfinite(nur), nur, 5.0)
    P = _prep(s, zr, nur, blk, valid)
    l_struct = 1.0 + math.log2(n_programs(len(P["daysets"])))
    val, prog = _best(P, l_struct)
    ex = exact(prog, s, zr, nur, blk, l_struct) if prog is not None else None
    fams = cfg.get("families") or ["DATED"]
    a_f = cfg["alpha"] / len(fams)
    rng = np.random.default_rng(cfg.get("seed_x", 89_700_000) + 31)

    def _draw(j):
        return {"D": _best(P, l_struct, int(rng.integers(7, 61)))[0]}

    obs = val if (prog is not None and ex is not None and ex > 0) else -1e9   # EXACT FIRST
    vals, taus, ks, drawn, nplan = sequential_null.run({"D": obs}, _draw, a_f, need_positive=True)
    tau = taus["D"]
    nm = np.asarray(vals["D"], float)
    acc = bool(prog is not None and val > tau and val > 0 and ex is not None and ex > 0)
    p = sequential_null.p_value(ks["D"], nplan) if ks["D"] <= sequential_null.k_allowed(a_f, nplan) else None
    return {"alpha_family": a_f, "tau": tau, "n_null": int(nm.size), "n_planned": nplan, "k": ks["D"],
            "p": p, "l_struct": l_struct, "best": prog,
            "G_screen": float(val) if np.isfinite(val) else None,
            "I_screen": float(val) if np.isfinite(val) else None,
            "G_exact": ex, "I_exact": ex, "accepted": acc,
            "null_values": [float(x) for x in nm],
            "day_sets": list(P["daysets"]), "zones": list(ZONES_LIST)}


def heldout_gains(s, grids, prog, n, shift_days=0):
    """Per-bar held-out gain (bits) of one DATED program alone on the return factor."""
    blk = np.where(s["presample"], -1, s["block"] - s["block"][~s["presample"]].min()).astype(np.int64)
    z = np.asarray(grids["r"]["z"], float)
    nu = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    bars = episode_bars(s, prog, shift_days)
    if bars.size == 0:
        return np.zeros(n)
    fr = fitting.fit(z, nu, blk, loc_cols=[(bars, np.ones(bars.size))], loc_signs=[0])
    return fr.bar_gains(n)

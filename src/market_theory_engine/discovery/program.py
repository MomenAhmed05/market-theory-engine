"""Canonical frozen Program representation, episode extraction, and signed bar scores."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..stream import MarketStream, to_epoch_sec

DAY = 288
ZONES_TZ = {"UTC": "UTC", "NY": "America/New_York", "LON": "Europe/London"}
_WD = ("Mon", "Tue", "Wed", "Thu", "Fri")
_NAMES_7 = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Program:
    """Typed accepted (or candidate) market mechanism program."""

    family: str
    params: dict
    target: str = "r"
    l_struct: float = 0.0
    score: float = 0.0
    p_value: float | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        fam = self.family
        if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC"):
            actor = [self.params["clock"], self.params["kernel"], int(self.params["w_post"])]
            d = {
                "family": fam,
                "actor": actor,
                "clock": actor[0],
                "S": float(self.score),
                "G": float(self.score),
                "p": self.p_value,
                "l_struct": float(self.l_struct),
                "target": self.target,
                "accepted": True,
            }
        elif fam == "PERIODIC":
            d = {
                "family": fam,
                "program": dict(self.params),
                **{k: v for k, v in self.params.items() if k != "bars"},
                "G": float(self.score),
                "G_exact": float(self.score),
                "p": self.p_value,
                "l_struct": float(self.l_struct),
                "accepted": True,
            }
        elif fam == "STATE-X":
            d = {
                "family": fam,
                "program": dict(self.params),
                "I": float(self.score),
                "I_exact": float(self.score),
                "p": self.p_value,
                "l_struct": float(self.l_struct),
                "target": self.target,
                "accepted": True,
            }
        else:
            d = {
                "family": fam,
                "program": dict(self.params),
                "G": float(self.score),
                "I": float(self.score),
                "p": self.p_value,
                "l_struct": float(self.l_struct),
                "target": self.target,
                "accepted": True,
            }
        if self.meta:
            d["meta"] = dict(self.meta)
        return d


def as_program(item: Program | dict) -> Program:
    if isinstance(item, Program):
        return item
    fam = str(item.get("family", ""))
    if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC") and item.get("actor"):
        a = item["actor"]
        params = {"clock": str(a[0]), "kernel": str(a[1]), "w_post": int(a[2])}
        tgt = "f" if fam == "CLOCK-FLOC" else "r"
    elif isinstance(item.get("program"), dict):
        params = dict(item["program"])
        if "bars" in item and item["bars"] is not None and "bars" not in params:
            params["bars"] = item["bars"]
        tgt = str(params.get("target", "f" if fam == "CLOCK-FLOC" else "r"))
    else:
        params = {k: v for k, v in item.items() if k not in ("family", "p", "G", "I", "S", "accepted", "meta")}
        tgt = str(item.get("target", "r"))
    score = item.get("G", item.get("I", item.get("S", item.get("G_exact", item.get("I_exact", 0.0)))))
    return Program(
        family=fam,
        params=params,
        target=tgt,
        l_struct=float(item.get("l_struct", 0.0) or 0.0),
        score=float(score) if score is not None else 0.0,
        p_value=item.get("p"),
        meta=dict(item.get("meta") or {}),
    )


def _day_mask_bool(dow: np.ndarray, mask: str | None) -> np.ndarray:
    if mask in (None, "all"):
        return np.ones(dow.size, dtype=bool)
    if mask in ("Mon-Fri", "Wkday"):
        return dow <= 4
    if mask == "MonThu":
        return dow <= 3
    if mask == "TueThu":
        return (dow >= 1) & (dow <= 3)
    if mask == "MonFri":
        return (dow == 0) | (dow == 4)
    if mask in _NAMES_7:
        return dow == _NAMES_7.index(mask)
    names = {i for i, nm in enumerate(_NAMES_7) if nm in mask}
    if names:
        return np.isin(dow, list(names))
    return np.ones(dow.size, dtype=bool)


def _expand_valid_episodes(ticks: np.ndarray, valid: np.ndarray, w_post: int, n: int) -> np.ndarray:
    if ticks.size == 0 or w_post <= 0:
        return np.zeros(0, dtype=np.int64)
    parts = []
    for t in ticks:
        k, u = 0, int(t)
        buf = []
        while k < w_post and u < n:
            if valid[u]:
                buf.append(u)
                k += 1
            u += 1
        if buf:
            parts.append(np.asarray(buf, dtype=np.int64))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def _zone_daysets(s: MarketStream, zone: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Pandas-2/3-safe local ToD bins, local-day index, and day-set flags for DATED programs."""
    ts = pd.DatetimeIndex(s.ts)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    loc = ts.tz_convert(ZONES_TZ.get(zone, "UTC"))
    tod = np.asarray(loc.hour * 12 + loc.minute // 5, dtype=np.int64)
    # Use naive calendar date string/epoch days so ns/us precision never breaks indexing
    day_int = (to_epoch_sec(loc.tz_localize(None).tz_localize("UTC")) // 86400).astype(np.int64)
    uniq, day_idx = np.unique(day_int, return_inverse=True)
    dates = pd.to_datetime(uniq * 86400, unit="s", utc=True)
    dow = np.asarray(dates.day_of_week, dtype=np.int64)
    dom = np.asarray(dates.day, dtype=np.int64)
    flags: dict[str, np.ndarray] = {"FIRST_FRIDAY": (dow == 4) & (dom <= 7)}
    last_bd = np.zeros(dates.size, dtype=bool)
    years, months = np.asarray(dates.year), np.asarray(dates.month)
    for y, m in sorted(set(zip(years.tolist(), months.tolist()))):
        d = pd.Timestamp(int(y), int(m), 1) + pd.offsets.MonthEnd(0)
        while d.day_of_week >= 5:
            d -= pd.Timedelta(days=1)
        last_bd |= (years == y) & (months == m) & (np.asarray(dates.day) == d.day)
    flags["LAST_BUSINESS_DAY"] = last_bd
    if s.caldays is not None and s.caldays.size == tod.size:
        cal = np.asarray(s.caldays, dtype=np.float64)
        hit = np.bincount(day_idx, weights=np.where(np.isfinite(cal) & (cal > 0.5), 1.0, 0.0), minlength=dates.size)
        flags["DATED_COL"] = hit > 0
    return tod, day_idx, flags


def _clock_ticks_from_name(s: MarketStream, clock_name: str, cond_set: tuple[str, ...]) -> np.ndarray:
    """Resolve a clock name (DAILY_HH:MM, NY_HH:MM, LON_HH:MM, COND@HH:MM) to tick indices."""
    from .families import clock_menu
    menu = dict(clock_menu(s, cond_set))
    if clock_name in menu:
        return np.flatnonzero(np.asarray(menu[clock_name], dtype=bool) & s.valid)
    return np.zeros(0, dtype=np.int64)


def _prefix_r(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(r)
    cs = np.r_[0.0, np.cumsum(np.where(fin, r, 0.0))]
    cn = np.r_[0, np.cumsum(fin.astype(np.int64))]
    return cs, cn


def episode_bars(s: MarketStream, prog: Program | dict, cond_set: tuple[str, ...] = (), grids: dict | None = None) -> np.ndarray:
    """Sorted unique episode bar indices of any Program. A rule of the custom search (OOV) looks at what the forecast
    left over, so it needs ``grids`` (or its stored bars)."""
    p = as_program(prog)
    n = s.ts.size
    valid = s.valid
    fam = p.family
    pr = p.params
    if "bars" in pr and pr["bars"] is not None:
        return np.unique(np.asarray(pr["bars"], dtype=np.int64))
    if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC"):
        cs_use = cond_set or (
            "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
            "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI",
        )
        ticks = _clock_ticks_from_name(s, str(pr["clock"]), cs_use)
        return _expand_valid_episodes(ticks, valid, int(pr["w_post"]), n)
    if fam == "PERIODIC":
        P, ph, w = int(pr["period_bars"]), int(pr["phase_bar"]), int(pr["w_post"])
        ticks = np.flatnonzero((np.arange(n) % P == ph) & valid)
        return _expand_valid_episodes(ticks, valid, w, n)
    if fam == "CLOCK-SIGNED":
        slot = int(pr["slot_bar"])
        k, w = int(pr["k"]), int(pr["w"])
        koff = max(k, 0)
        zone = str(pr.get("zone", "UTC"))
        tod = s.with_zone(zone).tod
        okday = _day_mask_bool(s.dow, pr.get("days", "all"))
        ticks = np.flatnonzero((tod == slot) & okday & valid)
        parts = [np.arange(t + koff, min(n, t + w), dtype=np.int64) for t in ticks if t + koff < n]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    if fam == "CLOCK-RET":
        slot = int(pr["slot_bar"])
        w = int(pr["w"])
        shift = 0 if pr.get("mode", "after") == "in" else 1
        tod = s.with_zone(str(pr.get("zone", "UTC"))).tod
        ticks = np.flatnonzero((tod == slot) & valid)
        parts = [np.arange(t + shift, min(n, t + shift + w), dtype=np.int64) for t in ticks if t + shift < n]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    if fam == "DATED":
        tod, day_idx, flags = _zone_daysets(s, str(pr.get("zone", "UTC")))
        ds = str(pr.get("day_set") or pr.get("dayset") or "")
        fl = flags.get(ds)
        if fl is None:
            return np.zeros(0, dtype=np.int64)
        ticks = np.flatnonzero((tod == int(pr["clock_bin"])) & fl[day_idx] & valid)
        w = int(pr["w_post"])
        parts = [np.arange(t + 1, min(n, t + w + 1), dtype=np.int64) for t in ticks if t + 1 < n]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)
    if fam == "OOV":
        if grids is None:
            raise ValueError("a rule of the custom search needs the forecast of the scan: pass grids")
        from .oov import episode_bars_for_grids
        return episode_bars_for_grids(s, pr, grids)
    if fam == "STATE-X":
        if "bars" in p.meta and p.meta["bars"] is not None:
            return np.unique(np.asarray(p.meta["bars"], dtype=np.int64))
        return np.zeros(0, dtype=np.int64)
    return np.zeros(0, dtype=np.int64)


def bar_scores(
    s: MarketStream,
    zr: np.ndarray,
    zf: np.ndarray,
    prog: Program | dict,
    cond_set: tuple[str, ...] = (
        "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun",
        "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI",
    ),
) -> np.ndarray | None:
    """Unified per-bar signed residual score of ``prog`` (NaN off episodes), for dating & diagnostics."""
    p = as_program(prog)
    n = s.ts.size
    valid = s.valid
    out = np.full(n, np.nan, dtype=np.float64)
    fam = p.family
    pr = p.params

    if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC"):
        ticks = _clock_ticks_from_name(s, str(pr["clock"]), cond_set)
        if ticks.size == 0:
            return None
        z = np.asarray(zf if fam == "CLOCK-FLOC" else zr, dtype=np.float64)
        ker = str(pr["kernel"])
        w = int(pr["w_post"])
        cs, cn = _prefix_r(s.f if fam == "CLOCK-FLOC" else s.r)
        for t in ticks:
            k, u = 0, int(t)
            while k < w and u < n:
                if valid[u]:
                    if np.isfinite(z[u]):
                        if ker == "VOL":
                            out[u] = z[u] * z[u] - 1.0
                        elif ker.startswith("PRICE"):
                            sgn = 1.0 if ker.endswith("+") else -1.0
                            out[u] = sgn * z[u]
                        elif ker.startswith("REVERSAL"):
                            wpre = int(ker[len("REVERSAL"):])
                            t0 = int(t)
                            if t0 - wpre >= 0 and cn[t0] - cn[t0 - wpre] == wpre:
                                rev = -(cs[t0] - cs[t0 - wpre])
                                out[u] = rev * z[u]
                    k += 1
                u += 1
        return out

    if fam == "CLOCK-SIGNED":
        slot, k, w = int(pr["slot_bar"]), int(pr["k"]), int(pr["w"])
        tgt = np.asarray(zf if pr.get("target") == "f" else zr, dtype=np.float64)
        src = np.asarray(s.f if pr.get("source") == "FLOW" else s.r, dtype=np.float64)
        tod = s.with_zone(str(pr.get("zone", "UTC"))).tod
        okday = _day_mask_bool(s.dow, pr.get("days", "all"))
        for t in np.flatnonzero((tod == slot) & okday & valid):
            if k > 0:
                sgn = float(np.sign(np.nansum(src[t : t + k])))
                lo = int(t) + k
            else:
                sgn = float(np.sign(np.nansum(src[max(0, int(t) + k) : int(t)])))
                lo = int(t)
            hi = min(n, int(t) + w)
            if sgn != 0.0 and lo < hi:
                out[lo:hi] = sgn * tgt[lo:hi]
        return out

    if fam == "CLOCK-RET":
        slot, T, w = int(pr["slot_bar"]), int(pr["T"]), int(pr["w"])
        shift = 0 if pr.get("mode", "after") == "in" else 1
        tgt = np.asarray(zf if pr.get("kernel") == "FLOW" else zr, dtype=np.float64)
        r0 = np.where(np.isfinite(s.r), s.r, 0.0)
        cr = np.r_[0.0, np.cumsum(r0)]
        tod = s.with_zone(str(pr.get("zone", "UTC"))).tod
        for t in np.flatnonzero((tod == slot) & valid):
            if t < T:
                continue
            sgn = float(np.sign(cr[t] - cr[t - T]))
            lo, hi = int(t) + shift, min(n, int(t) + shift + w)
            if sgn != 0.0 and lo < hi:
                out[lo:hi] = sgn * tgt[lo:hi]
        return out

    if fam == "PERIODIC":
        bars = episode_bars(s, p, cond_set=cond_set)
        if bars.size == 0:
            return None
        ker = str(pr.get("kernel", "PRICE+"))
        if ker == "VOL":
            out[bars] = zr[bars] ** 2 - 1.0
        elif ker.startswith("FLOW"):
            out[bars] = (1.0 if ker.endswith("+") else -1.0) * zf[bars]
        else:
            out[bars] = (1.0 if ker.endswith("+") else -1.0) * zr[bars]
        return out

    if fam == "DATED":
        bars = episode_bars(s, p, cond_set=cond_set)
        if bars.size == 0:
            return None
        ker = str(pr.get("kernel", "LOC"))
        if ker == "VOL":
            out[bars] = zr[bars] ** 2 - 1.0
        else:
            sgn = float(pr.get("sign", 1))
            if sgn == 0.0:
                sgn = 1.0
            out[bars] = sgn * zr[bars]
        return out

    if fam in ("STATE-X", "OOV"):
        bars = episode_bars(s, p, cond_set=cond_set)
        if bars.size == 0:
            return None
        ker = str(pr.get("kernel", "PRICE+"))
        if ker == "VOL":
            out[bars] = zr[bars] ** 2 - 1.0
        elif ker.startswith("FLOW"):
            sgn = float(pr.get("sign", 1 if ker.endswith("+") else -1)) or 1.0
            out[bars] = sgn * zf[bars]
        elif ker.startswith(("PRICE", "SIGN", "LOC")):
            sgn = float(pr.get("sign", 1 if ker.endswith("+") else -1)) or 1.0
            out[bars] = sgn * zr[bars]
        else:
            return None
        return out

    return None

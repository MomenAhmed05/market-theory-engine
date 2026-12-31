"""More questions for the exact search, for any bar size.

EXACT-DRIVE   at a clock time (or on each step of a cycle), on a set of days, follow or oppose an earlier move.
              The earlier move can be the last w bars, the same window one day or one week ago, or the last trading session.
              On daily bars the clock is the calendar: weekday, first or last days of the month, expiry week, month.
EXACT-SIGNED  follow or oppose an extreme move of either direction, or the first break of the recent high or low.

Each rule is one signed exposure per entry bar. Search, removal of overlapping rules, final check and profit report are
the same as for the other exact families, so one false-claim budget covers all of them.
"""
from __future__ import annotations

from threading import local

import numpy as np
import pandas as pd
from numba import njit, prange

from ..parallel import one_at_a_time

FAMILIES = ("EXACT-DRIVE", "EXACT-SIGNED")
DRIVE_WINDOWS = (1, 3, 12, 36, 72, 144, 288, 864, 2016)      # 5-minute bars; scaled to the bar size
DAILY_WINDOWS = (1, 5, 20, 60, 250)
SIGNED_LEVELS = (0.05, 0.01, 0.002, 0.0005)
BIG = 0.10                                                   # "large earlier move": the past-only top tenth
CYCLES = (12, 17, 24, 25, 36, 48, 60, 72, 84, 96, 108, 144)
SESSION = {"Tokyo": ("Asia/Tokyo", 540, 900), "London": ("Europe/London", 480, 990), "NewYork": ("America/New_York", 570, 960)}


def scaled(ws, bpd: int) -> tuple[int, ...]:
    return tuple(sorted({max(1, round(w * bpd / 288)) for w in ws}))


@njit(cache=True, nogil=True)
def _weighted_day(t, i, e, C, w, lag, bpd, d0, d1, S):
    """Sum of e * target over [t+lag, t+lag+w) per day of entry; trades longer than one day are booked day by day."""
    A = np.zeros((S, d1 - d0))
    lo, hi = d0 * bpd, d1 * bpd
    for k in range(t.size):
        a = t[k] + lag
        if t[k] < lo or a + w > hi:
            continue
        if w > bpd:
            for q in range(a, a + w):
                A[i[k], q // bpd - d0] += e[k] * (C[q + 1, i[k]] - C[q, i[k]])
        else:
            A[i[k], t[k] // bpd - d0] += e[k] * (C[a + w, i[k]] - C[a, i[k]])
    return A


@njit(cache=True, nogil=True)
def _group_weighted(C, ok, e, n, w, lag):
    out = np.zeros(n)
    for t in range(n):
        a = min(t + lag, n)
        b = min(a + w, n)
        q = min(a, n - 1)
        x = 0.0
        for i in range(C.shape[1]):
            if ok[q, i] and e[t, i] != 0:
                x += e[t, i] * (C[b, i] - C[a, i])
        out[t] = x
    return out


@njit(cache=True, nogil=True)
def _by_phase(g, bpd, nd, period):
    """Sum per day and phase of a cycle."""
    out = np.zeros((nd, period))
    for t in range(nd * bpd):
        out[t // bpd, t % period] += g[t]
    return out


@one_at_a_time
@njit(parallel=True, cache=True)
def _signed_events(v, lo, hi, ok, w, lag, block):
    """Entries at the first bar beyond either past-only level, one trade at a time, with the side of the move."""
    T, S = v.shape
    cap = T // max(1, w) + 1
    tt = np.empty((S, cap), dtype=np.int64)
    ee = np.empty((S, cap), dtype=np.float64)
    nn = np.zeros(S, dtype=np.int64)
    for i in prange(S):
        t, m = 0, 0
        while t < T - w - lag:
            b, x = t // block, v[t, i]
            s = 1.0 if x > hi[b, i] else (-1.0 if x < lo[b, i] else 0.0)
            if s != 0.0 and ok[t + lag, i]:
                tt[i, m], ee[i, m] = t, s
                m += 1
                t += w
            else:
                t += 1
        nn[i] = m
    return tt, ee, nn


class MoreMixin:
    """Extra families for ``ExactScanner``."""

    # -- what happened before -------------------------------------------------
    def _drive_menu(self) -> list[str]:
        P = self.P
        if P.bpd == 1:
            return ["none"] + [f"RET{w}" for w in DAILY_WINDOWS]
        src = ["RET"] + (["FLOW"] if P.F is not None else [])
        out = [f"{s}{w}" for s in src for w in scaled(DRIVE_WINDOWS, P.bpd)]
        if P.bpd >= 24:
            out += [f"{s}_{q}" for s in src for q in SESSION]
            out += [f"{s}{w}!" for s in src for w in scaled(DRIVE_WINDOWS, P.bpd) if w >= P.bpd // 4]
        return ["none"] + out + ["SAME1", "SAMEWD", "SAME7"]

    def _cum_source(self, src: str) -> np.ndarray:
        key = f"_cs_{src}"
        if key not in self.sv:
            x = np.clip(np.nan_to_num(self.P.r), -5000, 5000) if src == "RET" else np.clip(np.nan_to_num(self.P.F), -8, 8)
            self.sv[key] = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0, dtype=np.float64)])
        return self.sv[key]

    def _drive(self, nm: str, w: int) -> np.ndarray:
        """Sign of the earlier move, known before bar t. ``w`` is the holding time (used by the same-window drives)."""
        key = f"_d_{nm}" + (f"_{w}" if nm.startswith("SAME") else "")
        if key in self.sv:
            return self.sv[key]
        from . import exact as J
        P, T = self.P, self.P.Z.shape[0]
        v = np.zeros((T, P.S))
        if nm == "none":
            v += 1.0
        elif nm.startswith("SAME"):
            C, t = self._cum_source("RET"), np.arange(T)
            if nm == "SAMEWD":                           # the last weekday: Friday for Saturday, Sunday and Monday
                dow = np.asarray(pd.to_datetime(P.ts_sec[:T], unit="s").day_of_week)
                k = np.where(dow == 0, 3, np.where(dow == 6, 2, 1)) * P.bpd
            else:
                k = np.full(T, int(nm[4:]) * P.bpd)
            ok = (t >= k) & (k > w + self.lag)
            a = t[ok] - k[ok] + self.lag
            v[ok] = C[a + w] - C[a]
        elif "_" in nm:                                  # the last completed trading session
            src, q = nm.split("_")
            zone, a, z = SESSION[q]
            loc = pd.DatetimeIndex(pd.to_datetime(P.ts_sec[:T], unit="s", utc=True)).tz_convert(zone)
            m = np.asarray(loc.hour * 60 + loc.minute)
            on = (m >= a) & (m < z) & (np.asarray(loc.day_of_week) < 5)
            st = np.flatnonzero(on & ~np.r_[False, on[:-1]])
            en = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
            C = self._cum_source(src)
            j = np.searchsorted(en, np.arange(T), side="right") - 1
            k = j >= 0
            v[k] = C[en[j[k]]] - C[st[j[k]]]
        else:
            big, nm_ = nm.endswith("!"), nm.rstrip("!")
            src = nm_.rstrip("0123456789")
            L, C = int(nm_[len(src):]), self._cum_source(src)
            v[L:] = C[L:T] - C[: max(T - L, 0)]
            if big:                                      # only after an unusually large earlier move
                a = np.abs(v).astype(np.float32)
                a[:L] = np.nan
                q = J.past_quantiles(P, a, np.array([1 - BIG]))[:, :, 0]
                v = np.where(a > q[np.arange(T) // self.block], v, 0.0)
        self.sv[key] = np.sign(v).astype(np.int8)
        return self.sv[key]

    # -- calendar -------------------------------------------------------------
    def _day_sets(self, zone: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Bar index per local day and slot, and the day sets every trader knows. A day set never uses prices."""
        key = f"_sets_{zone}"
        if key not in self.sv:
            P = self.P
            if P.bpd == 1:
                d = pd.DatetimeIndex(pd.to_datetime(P.ts_sec, unit="s", utc=True)).tz_localize(None).normalize()
                ix = np.arange(d.size)[:, None]
            else:
                ix, _ = self._calendar(zone)
                first = pd.Timestamp(int(P.ts_sec[0]), unit="s", tz="UTC")
                first = first.tz_convert({"NY": "America/New_York", "LON": "Europe/London"}.get(zone, "UTC")).tz_localize(None).normalize()
                d = first + pd.to_timedelta(np.arange(ix.shape[0]), unit="D")
            wd, dom = np.asarray(d.day_of_week), np.asarray(d.day)
            left = np.asarray(d.days_in_month) - dom
            fl = {"all": np.ones(d.size, bool), "Wkday": wd < 5, "MonthStart3": (dom <= 3) & (wd < 5), "MonthEnd3": (left < 3) & (wd < 5),
                  "TurnOfMonth": ((dom <= 3) | (left < 2)) & (wd < 5), "ExpiryFriday": (wd == 4) & (dom >= 15) & (dom <= 21),
                  "ExpiryWeek": (dom - wd >= 11) & (dom - wd <= 17) & (wd < 5)}
            if P.bpd == 1:
                fl.update({n: wd == j for j, n in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri"))})
                fl.update({f"Month{m:02d}": np.asarray(d.month) == m for m in range(1, 13)})
                for n in (2, 5):                                   # the turn of the month is rarely exactly 3 days
                    fl[f"MonthStart{n}"], fl[f"MonthEnd{n}"] = dom <= n, left < n
            self.sv[key] = (ix, fl)
        return self.sv[key]

    # -- clock x earlier move -------------------------------------------------
    def _drive_matrix(self, target: str, nm: str, w: int, zone: str, period: int, d1: int, d0: int | None = None) -> np.ndarray:
        """Evidence per day (rows) and entry slot (columns). For order flow the level and the normal shape of the day are
        taken out: a busy open is not a finding."""
        P = self.P
        n = P.nd * P.bpd
        d0 = self.warm if d0 is None else max(d0, self.warm)
        key = ("dm", target, nm, w, d0, d1)
        if getattr(self._dm, "key", None) != key:
            g = _group_weighted(self.C(target), self.ok, self._drive(nm, w)[:n], n, int(w), int(self.lag))
            g[max(0, d1 * P.bpd - w - self.lag):] = 0.0
            g[: d0 * P.bpd] = 0.0
            if target == "FLOW" and P.bpd > 1:
                g[d0 * P.bpd : d1 * P.bpd] = self._sharp(g, w, d0, d1).ravel()
            self._dm.key, self._dm.g = key, g
        g = self._dm.g
        if period:
            return _by_phase(g, P.bpd, P.nd, int(period))
        ix, _ = self._day_sets(zone)
        return np.where(ix >= 0, g[np.maximum(ix, 0)], 0.0)

    def search_drives(self, target: str) -> list:
        P, cfg = self.P, self.cfg
        ws = (1,) if P.bpd == 1 else scaled(cfg.exact_clock_wposts, P.bpd)      # daily: one day per entry, so days stay separate evidence
        d1 = self.cut
        flat = ("UTC",) if P.bpd == 1 else tuple(cfg.cs_zones)
        few = tuple(z for z in flat if z != "LON") or flat         # London time is UTC for half of the year

        # buying goes on for a while in every market: a habit, not a finding
        names = [nm for nm in self._drive_menu() if not (target == "FLOW" and nm.startswith("FLOW"))]

        def items(nm):
            for w in ws:
                for zone in flat if nm == "none" else few:
                    M = self._drive_matrix(target, nm, w, zone, 0, d1)
                    nd = min(len(M), d1 + 1)
                    fl = self._day_sets(zone)[1]
                    if nm == "none":                             # plain clock rules of all days belong to EXACT-CLOCK
                        fl = {k: v for k, v in fl.items() if k not in ("all", "Wkday") or P.bpd == 1 and k != "all"}
                    elif P.bpd > 1:
                        fl = {k: fl[k] for k in ("all", "Wkday", "TurnOfMonth", "ExpiryFriday")}
                        if not (M[:nd][~fl["Wkday"][:nd]] != 0).any():          # closed on weekends: the same set twice
                            fl.pop("Wkday")
                    yield {"zone": zone, "w_post": int(w), "drive": nm}, M[:nd], [(k, v[:nd]) for k, v in fl.items()], nd
                if P.bpd >= 96 and not (target == "FLOW" and nm == "none"):      # plain flow cycles belong to EXACT-CYCLE
                    for per in scaled(CYCLES, P.bpd):
                        if per > w:
                            yield ({"zone": "UTC", "w_post": int(w), "drive": nm, "period_bars": int(per)},
                                   self._drive_matrix(target, nm, w, "UTC", per, d1)[:d1], [("all", np.ones(d1, bool))], d1)

        return self._flip_block([items(nm) for nm in names], min(128, int(cfg.exact_flips)), self._loose(), "EXACT-DRIVE", target)

    # -- extreme moves of either side, breaks ---------------------------------
    def _signed_menu(self) -> list[dict]:
        from . import exact as J
        P = self.P
        ws = J.menu_windows(P)
        nms = [f"RET{w}" for w in ws] + ([f"FLOW{w}" for w in ws] if P.F is not None else [])
        hold = J.menu_holds(P, self.cfg.exact_wposts)
        out = [{"state": n, "level": float(q), "w_post": int(w)} for n in nms for q in SIGNED_LEVELS if q * 60 * P.bpd >= 5 or q >= 0.002 for w in hold]
        brk = (20, 60, 250) if P.bpd == 1 else scaled((72, 288, 2016), P.bpd)
        return out + [{"state": f"BREAK{b}", "level": 0.0, "w_post": int(w)} for b in brk if b > 1 for w in hold]

    def _extreme(self, nm: str, q: float) -> tuple[np.ndarray, np.ndarray]:
        from . import exact as J
        if q in self.cfg.exact_levels:
            return self._th(nm, "lower", q), self._th(nm, "upper", q)
        key = f"_x_{nm}_{q}"
        if key not in self.sv:
            self.sv[key] = J.past_quantiles(self.P, self.sv[nm], np.array([q, 1 - q]))
        return self.sv[key][:, :, 0], self.sv[key][:, :, 1]

    def signed_events(self, prog: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P, nm, w = self.P, prog["state"], int(prog["w_post"])
        key = ("sg", nm, prog["level"], w)
        if key in self._ev:
            return self._ev[key]
        if nm.startswith("BREAK"):
            if nm not in self.sv:
                L = int(nm[5:])
                c = pd.DataFrame(self._cum_source("RET")[1:])
                hi, lo = c.rolling(L, min_periods=L).max().shift(1), c.rolling(L, min_periods=L).min().shift(1)
                x = ((c > hi).astype(np.float32) - (c < lo).astype(np.float32))
                quiet = x.abs().rolling(max(1, L // 6), min_periods=1).sum().shift(1).fillna(0) == 0
                x = x.where(quiet, 0.0).to_numpy()                 # a trend makes a new high on many bars: only the first one is news
                v = np.zeros_like(x)
                v[1:] = x[:-1]                                     # known at the close of the bar before entry
                self.sv[nm] = v
            v, th = self.sv[nm], np.full((P.Z.shape[0] // self.block + 1, P.S), 0.5, np.float32)
            tt, ee, nn = _signed_events(v, -th, th, self.ok, w, self.lag, self.block)
        else:
            self.load_state(nm)
            q = float(prog["level"])
            lo, hi = self._extreme(nm, q)
            tt, ee, nn = _signed_events(self.sv[nm], lo, hi, self.ok, w, self.lag, self.block)
        i = np.repeat(np.arange(P.S), nn)
        cat = lambda A, ty: np.concatenate([A[j, : nn[j]] for j in range(P.S)]).astype(ty)
        out = (cat(tt, np.int64), i.astype(np.int64), cat(ee, np.float64))
        if i.size < 300_000:
            self._ev[key] = out
        return out

    def search_signed(self, target: str) -> list:
        from . import exact as J
        menu = self._signed_menu()
        d0, d1 = self.warm, self.cut
        Sg = J._signs(d1 - d0, int(self.cfg.exact_flips), int(self.cfg.exact_seed))
        D = np.zeros((len(menu), d1 - d0))
        for k, p in enumerate(menu):
            t, i, e = self.signed_events(p)
            D[k] = _weighted_day(t, i, e, self.C(target), int(p["w_post"]), self.lag, self.P.bpd, d0, d1, self.P.S).sum(0)
        U, act = J._unit(D), (D != 0).sum(1)
        mx = np.maximum(np.abs(J._fair(U @ Sg, act[:, None])).max(0), np.zeros(Sg.shape[1], np.float32))
        t_ = J._fair(U.sum(1), act)
        self.info["rules_tested"] += len(menu)
        self.info["searches"] = self.info.get("searches", 0) + 1
        bar = float(np.quantile(mx, 1 - self._loose()))
        out = [J._Rule("EXACT-SIGNED", menu[k], target, float(np.sign(t_[k])), float(abs(t_[k])), J._p_max(mx, float(abs(t_[k]))))
               for k in np.flatnonzero(np.abs(t_) >= bar)]
        self.info["blocks"][f"EXACT-SIGNED/{target}"] = {"rules": len(menu), "proposed": len(out), "bar": round(bar, 3)}
        return out

    # -- shared entry points ---------------------------------------------------
    def more_events(self, c) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p, P = c.prog, self.P
        if c.family == "EXACT-SIGNED":
            return self.signed_events(p)
        n = P.nd * P.bpd
        if p.get("period_bars"):
            tk = np.arange(int(p["phase_bar"] if "phase_bar" in p else p["slot_bar"]), n, int(p["period_bars"]))
        else:
            ix, fl = self._day_sets(p["zone"])
            tk = ix[fl[p["days"]], int(p["slot_bar"])]
            tk = tk[tk >= 0]
        tk = tk[tk + self.lag < n]
        e = self._drive(p["drive"], int(p["w_post"]))[tk]
        k, i = np.nonzero((e != 0) & self.ok[tk + self.lag])
        return tk[k], i.astype(np.int64), e[k, i].astype(np.float64)

    def more_evidence(self, c, t, i, e, d0: int, d1: int) -> np.ndarray:
        p, w = c.prog, int(c.prog["w_post"])
        if c.family == "EXACT-DRIVE" and c.target == "FLOW" and self.P.bpd > 1:     # against the level of the same day
            n = self.P.nd * self.P.bpd
            self._dm = local()
            self._drive_matrix("FLOW", p["drive"], w, "UTC", 0, d1, d0)
            g = self._dm.g
            k = np.unique(t[(t >= d0 * self.P.bpd) & (t < min(n, d1 * self.P.bpd))])
            out = c.sign * np.bincount(k // self.P.bpd - d0, g[k], minlength=d1 - d0)
            self._dm = local()
            return out
        return c.sign * _weighted_day(t, i, e, self.C(c.target), w, self.lag, self.P.bpd, d0, d1, self.P.S).sum(0)


# -- plain words ---------------------------------------------------------------
_SETS = {"all": "Every day", "Wkday": "On weekdays", "MonthStart3": "On weekdays among the first 3 days of the month",
         "MonthEnd3": "On weekdays among the last 3 days of the month", "TurnOfMonth": "On weekdays at the turn of the month",
         "ExpiryFriday": "On the third Friday (options expiry)", "ExpiryWeek": "In the options expiry week",
         "MonthStart2": "In the first 2 days of the month", "MonthStart5": "In the first 5 days of the month",
         "MonthEnd2": "In the last 2 days of the month", "MonthEnd5": "In the last 5 days of the month",
         "Mon": "On Mondays", "Tue": "On Tuesdays", "Wed": "On Wednesdays", "Thu": "On Thursdays", "Fri": "On Fridays"}
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def drive_words(nm: str, dur) -> str:
    """The earlier move of a EXACT-DRIVE rule in words. ``dur``: function that turns bars into a time span."""
    if nm.startswith("SAME"):
        return "its own move in the same window " + {"SAME1": "one day ago", "SAMEWD": "on the last weekday", "SAME7": "one week ago"}[nm]
    big, nm = nm.endswith("!"), nm.rstrip("!")
    what = "order flow" if nm.startswith("FLOW") else "price move"
    if "_" in nm:
        return f"its {what} in the last {nm.split('_')[1].replace('NewYork', 'New York')} session"
    return f"its {'unusually large ' if big else ''}{what} over the last {dur(nm.lstrip('FLOWRET'))}"


def more_words(fam: str, p: dict, target: str, up: bool, when: str, dur, state_words) -> str:
    """One plain sentence for a rule of the families in this module."""
    thing = {"FLOW": "order flow"}.get(target, "price")
    goes = f"{thing} {'follows' if up else 'moves against'}"
    if fam == "EXACT-DRIVE":
        zone = {"NY": "New York time", "LON": "London time"}.get(p.get("zone"), "UTC")
        days = str(p.get("days", "all"))
        first = f"In {_MONTHS[int(days[5:]) - 1]}" if days.startswith("Month") and days[5:].isdigit() else _SETS.get(days, days)
        if p.get("period_bars"):
            first = f"Every {dur(p['period_bars'])}"
        elif p.get("slot") and int(p.get("slots", 2)) > 1:
            first += f" at {p['slot']} {zone}"
        if p.get("drive") == "none":
            return f"{first}: {thing} {'rises' if up else 'falls'} over {when}"
        return f"{first}: {goes} {drive_words(str(p['drive']), dur)}, over {when}"
    nm = str(p["state"])
    if nm.startswith("BREAK"):
        return f"When the price breaks the high or low of the last {dur(nm[5:])}: {goes} the break over {when}"
    lv = 100 * float(p["level"])
    return f"When {state_words(nm)} is extreme, up or down (strongest {lv:.3g}% on each side): {goes} that move over {when}"

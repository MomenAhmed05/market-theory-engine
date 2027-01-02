"""Exact search: more questions about one market, each with an exact test.

1. Whole-day sign flips. Every rule is reduced to one number per day (its evidence on that day). If a rule is luck, the
   sign of each day is a coin toss. Flipping whole days keeps every dependence between rules and inside a day, so the
   largest score over ALL rules has an exact null.
2. Loose search, strict proof. The first 2/3 proposes candidates. Only the unseen last 1/3 can turn a candidate into a
   claim (one error budget over all candidates, both halves positive).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import math
from threading import local

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.special import ndtri, stdtr

from ..config import EngineConfig
from ..parallel import one_at_a_time, run_all
from ..stream import ZONES, MarketStream, to_epoch_sec
from .exact_more import FAMILIES as MORE, MoreMixin

LN2 = math.log(2.0)
Z_CLIP = 8.0
CARRY = "x_carry_bp"      # optional column: bp paid by a long position at that bar; enters profit, never a state
STATE_WINDOWS = (1, 3, 12, 48, 288, 2016)
MOVE_WINDOWS = (12, 36, 72, 288, 864, 2016)
TREND_WINDOWS = (1, 3, 12, 72, 288)
CYCLE_WPOST = (1, 3, 6)
DAILY = ("all", "Wkday", "MonThu", "TueThu", "MonFri", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")   # day sets that repeat the normal week
SESSIONS = (("Asia/Tokyo", 540, 900), ("Europe/London", 480, 990), ("America/New_York", 570, 960))      # open and close, local minutes
MIN_DAYS_ACTIVE = 8
ECHO = 0.5                # a rule must keep this share of its strength after stronger rules are taken out
DOW = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


# ---------------------------------------------------------------------------
# panel
# ---------------------------------------------------------------------------
@dataclass
class Panel:
    """One market on a native-bar grid of whole UTC days. Every array is (bars, 1)."""

    names: list[str]
    t0: int                       # epoch seconds of the first bar
    step_sec: int                 # native bar length in seconds
    bpd: int                      # bars per day (1 for daily or coarser data)
    Z: np.ndarray
    NU: np.ndarray
    F: np.ndarray | None
    NUF: np.ndarray | None
    r: np.ndarray                 # return in bp
    sig: np.ndarray               # past-only scale in bp
    exo: dict[str, np.ndarray] = field(default_factory=dict)
    ts_sec: np.ndarray | None = None
    caldays: np.ndarray | None = None   # optional custom day flags, one per day
    members: dict = field(default_factory=dict)

    @property
    def nd(self) -> int:
        return self.Z.shape[0] // self.bpd

    @property
    def S(self) -> int:
        return self.Z.shape[1]

    def day_ts(self) -> pd.DatetimeIndex:
        return pd.to_datetime(self.ts_sec[:: self.bpd][: self.nd], unit="s", utc=True)


def first_minute(s: MarketStream) -> int:
    """Seconds between a full step of the clock and the start of the bars: 1,800 for hourly bars that start at half past."""
    size = int(s.bar_steps) * 300
    if size >= 86_400:
        return 0
    t = np.asarray(s.ts_sec)[np.isfinite(s.r)] % size
    if not t.size:
        return 0
    v, n = np.unique(t, return_counts=True)
    return int(v[np.argmax(n)])


def usual_first_minute(streams: dict[str, MarketStream]) -> int:
    v, n = np.unique([first_minute(x) for x in streams.values()], return_counts=True)
    return int(v[np.argmax(n)])


def build_panel(streams: dict[str, MarketStream], grids: dict[str, dict]) -> Panel:
    """Put the residuals on a grid without holes (missing bars carry no evidence)."""
    names = sorted(streams)
    if len(names) != 1:
        raise ValueError("needs one market")
    step = streams[names[0]].bar_steps
    if step >= 288:
        ts = np.unique(np.concatenate([streams[k].ts_sec for k in names]))
        bpd, step_sec = 1, 86_400
    else:
        if 288 % step:
            raise ValueError("bar size must divide one day")
        step_sec, bpd = step * 300, 288 // step
        a = min(int(streams[k].ts_sec[0]) for k in names) // 86_400 * 86_400
        b = (max(int(streams[k].ts_sec[-1]) for k in names) // 86_400 + 1) * 86_400
        shift = usual_first_minute(streams)                  # hourly bars of US stocks start at half past, not at the full hour
        ts = np.arange(a + shift, b + shift, step_sec, dtype=np.int64)
    T, S = ts.size, len(names)

    def grid(get) -> np.ndarray:
        M = np.full((T, S), np.nan, dtype=np.float32)
        for j, k in enumerate(names):
            v = get(k)
            if v is None:
                continue
            pos = np.searchsorted(ts, streams[k].ts_sec)
            ok = (pos < T) & np.isfinite(v)
            ok &= ts[np.minimum(pos, T - 1)] == streams[k].ts_sec
            M[pos[ok], j] = np.asarray(v, dtype=np.float32)[ok]
        return M

    flow = any(streams[k].has_flow and np.isfinite(grids[k]["f"]["z"]).any() for k in names)
    exo_names = sorted({c for k in names for c in streams[k].exo})
    cal = None
    for k in names:
        c = streams[k].caldays
        if c is not None:
            hit = (np.nan_to_num(np.asarray(c, dtype=float)) > 0.5)
            dd = np.searchsorted(ts, streams[k].ts_sec[hit]) // bpd          # daily bars: the row, not the calendar day (weekends have no row)
            cal = np.zeros(max(1, T // bpd), dtype=bool) if cal is None else cal
            cal[np.unique(dd[(dd >= 0) & (dd < cal.size)])] = True
    return Panel(
        names=names, t0=int(ts[0]), step_sec=step_sec, bpd=bpd,
        Z=grid(lambda k: grids[k]["r"]["z"]), NU=grid(lambda k: grids[k]["r"]["nu"]),
        F=grid(lambda k: grids[k]["f"]["z"]) if flow else None,
        NUF=grid(lambda k: grids[k]["f"]["nu"]) if flow else None,
        r=grid(lambda k: streams[k].r), sig=grid(lambda k: grids[k]["r"]["sig"]),
        exo={c: grid(lambda k, c=c: streams[k].exo.get(c)) for c in exo_names},
        ts_sec=ts, caldays=cal,
    )


# ---------------------------------------------------------------------------
# scores
# ---------------------------------------------------------------------------
def _score(Z: np.ndarray, NU: np.ndarray, kind: str) -> np.ndarray:
    """Student-t score of a location shift, or of a scale change. Missing bars score zero."""
    ok = np.isfinite(Z)
    nu = np.where(np.isfinite(NU), NU, 5.0)
    z = np.where(ok, Z, 0.0)
    w = (nu + 1.0) / (nu + z * z)
    if kind == "VOL":                       # size of the move as a symmetric normal score, so a day flip is a fair coin
        s = np.clip(ndtri(np.clip(2.0 * stdtr(nu, np.abs(z)) - 1.0, 1e-5, 1.0 - 1e-5)), -4.0, 4.0)
    else:
        s = w * z
    return np.where(ok, s, 0.0)


def _cum(G: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, G.shape[1])), np.cumsum(G, axis=0, dtype=np.float64)])


def outright_returns(P: Panel) -> np.ndarray:
    """Return in bp minus carry, as it was. Only for printed profit and tradeable(): the search cuts large moves, this does not."""
    r = np.nan_to_num(P.r).astype(np.float64)
    if CARRY in P.exo:
        r -= np.nan_to_num(P.exo[CARRY])
    return np.where(np.isfinite(P.r), r, 0.0)


def big_move_trades(P: Panel, i: np.ndarray, start: np.ndarray, w: int) -> int:
    """Trades that hold a one-bar move above 50% (a wild market, or a file error such as a split): their profit contains it."""
    hit = _cum((np.abs(np.nan_to_num(P.r)) > 5000).astype(np.float64))
    return int((hit[start + w, i] > hit[start, i]).sum())


# ---------------------------------------------------------------------------
# states (every value at bar t uses bars before t only)
# ---------------------------------------------------------------------------
def _back(A: np.ndarray, w: int) -> np.ndarray:
    c = _cum(A)
    v = np.full(A.shape, np.nan, dtype=np.float32)
    v[w:] = ((c[w:-1] - c[: -w - 1]) / math.sqrt(w)).astype(np.float32)
    return v


def _lag(A: np.ndarray, k: int = 1) -> np.ndarray:
    v = np.full(A.shape, np.nan, dtype=np.float32)
    v[k:] = A[:-k]
    return v


def _ffill(A: np.ndarray, limit: int) -> np.ndarray:
    return pd.DataFrame(A).ffill(limit=limit).to_numpy(dtype=np.float32)


DAILY_MENU_WINDOWS = (1, 2, 3, 5, 10, 20, 40, 60)   # daily bars: look-backs, holding times and extra level of the menus
DAILY_MENU_HOLDS = (1, 3, 5, 10, 20)
DAILY_MENU_LEVELS = (0.02,)
HOUR_MENU_WINDOWS = (1, 2, 4, 8, 24, 48, 168)        # bars of 15 minutes to 4 hours: extra look-backs and holding times, in hours
HOUR_MENU_HOLDS = (1, 2, 4, 8, 24)


def _with_hours(base, hours: tuple[int, ...], bpd: int) -> tuple[int, ...]:
    return tuple(sorted(set(base) | {max(1, round(h * bpd / 24)) for h in hours}))


def menu_holds(P: Panel, wposts) -> tuple[int, ...]:
    """Holding times that the search asks about."""
    if P.bpd == 288:
        return tuple(wposts)
    if P.bpd == 1:
        return DAILY_MENU_HOLDS
    return _with_hours({max(1, round(w * P.bpd / 288)) for w in wposts}, HOUR_MENU_HOLDS, P.bpd)


def state_windows(P: Panel) -> tuple[int, ...]:
    if P.bpd == 288:
        return STATE_WINDOWS
    if P.bpd == 1:
        return (1, 5, 20, 60)
    return tuple(sorted({max(1, round(w * P.bpd / 288)) for w in STATE_WINDOWS}))


def menu_windows(P: Panel) -> tuple[int, ...]:
    """Look-backs the search asks about. Finer than ``state_windows`` on daily bars: with the coarse list an
    oracle could not reach many real patterns, because their look-back fell between two questions."""
    if P.bpd == 1:
        return DAILY_MENU_WINDOWS
    return state_windows(P) if P.bpd == 288 else _with_hours(state_windows(P), HOUR_MENU_WINDOWS, P.bpd)


def state_names(P: Panel, menu: tuple[int, ...] | None = None) -> list[str]:
    base = state_windows(P)
    ws = menu or base
    mv = ws if P.bpd == 1 else tuple(sorted({max(1, round(w * P.bpd / 288)) for w in MOVE_WINDOWS}))
    out = [f"RET{w}" for w in ws] + [f"MOVE{w}" for w in mv] + [f"DOWN{ws[-1]}", f"UP{ws[-1]}"]
    if P.F is not None:
        out += [f"FLOW{w}" for w in ws]
    out.append(f"VOLR{ws[-2]}")
    for c in P.exo:
        if c == CARRY:
            continue
        n = c[2:] if c.startswith("x_") else c
        out += [f"X_{n}", f"DX_{n}_{base[-2]}", f"DX_{n}_{base[-1]}"]
    return out


def state_value(P: Panel, name: str) -> np.ndarray:
    """One state matrix. RET own past move (in units of its normal size), MOVE own past move in bp, DOWN / UP
    distance from the recent high / low, FLOW order flow,
    VOLR recent size of moves, X_* a user column, DX_* its change."""
    z = np.clip(np.nan_to_num(P.Z), -Z_CLIP, Z_CLIP)
    ok = np.isfinite(P.Z)
    if name.startswith(("X_", "DX_")):
        body = name.split("_", 1)[1]
        if name.startswith("DX_"):
            body, w = body.rsplit("_", 1)
        key = "x_" + body if "x_" + body in P.exo else body
        x = _ffill(P.exo[key], max(1, P.bpd // 4))
        return _lag(x) if name.startswith("X_") else _lag(x) - _lag(x, 1 + int(w))
    stem = name.rstrip("0123456789")
    w = int(name[len(stem):])
    if stem == "RET":
        v = _back(z, w)
    elif stem == "MOVE":
        v = _back(np.clip(np.nan_to_num(P.r), -5000, 5000), w)
    elif stem in ("DOWN", "UP"):             # distance from the highest / lowest price of the window, in bp
        c = pd.DataFrame(np.cumsum(np.clip(np.nan_to_num(P.r), -5000, 5000), 0, dtype=np.float64))
        ref = c.rolling(w, min_periods=w).max() if stem == "DOWN" else c.rolling(w, min_periods=w).min()
        v = _lag((c - ref).to_numpy(dtype=np.float32))
    elif stem == "FLOW":
        v = _back(np.clip(np.nan_to_num(P.F), -Z_CLIP, Z_CLIP), w)
    elif stem == "VOLR":
        v = _back(np.where(ok, z * z - 1.0, 0.0), w)
    else:
        raise ValueError(f"unknown state {name!r}")
    v[~_lag(ok.astype(np.float32)).astype(bool)] = np.nan
    return v


@one_at_a_time
@njit(parallel=True, cache=True)
def _past_quantiles(v, qs, bpd, past, every, min_n):
    T, S = v.shape
    nb = (T // bpd + every - 1) // every
    out = np.full((nb, S, qs.size), np.nan, dtype=np.float32)
    for i in prange(S):
        buf = np.empty(past * bpd, dtype=np.float32)
        for b in range(nb):
            d = b * every
            m = 0
            for t in range(max(0, d - past) * bpd, d * bpd):
                x = v[t, i]
                if np.isfinite(x):
                    buf[m] = x
                    m += 1
            if m < min_n[i]:
                continue
            s = np.sort(buf[:m])
            for q in range(qs.size):
                p = qs[q] * (m - 1)
                k = int(p)
                out[b, i, q] = s[k] if k + 1 >= m else s[k] + (p - k) * (s[k + 1] - s[k])
    return out


def bars_of_a_day(P: Panel) -> np.ndarray:
    """Per market: how many bars a usual trading day has. A market that is open for less than half of the day (stocks) has fewer
    than the ``bpd`` places of the grid; without this it would never have enough values for a limit, and no rule could fire."""
    n = np.isfinite(P.Z[: P.nd * P.bpd]).reshape(P.nd, P.bpd, -1).sum(1)
    usual = np.array([np.median(x[x > 0]) if (x > 0).any() else P.bpd for x in n.T])
    return np.where(usual < P.bpd / 2, usual, P.bpd).astype(np.int64)


def past_quantiles(P: Panel, v: np.ndarray, qs, every: int = 5) -> np.ndarray:
    past = 60 if P.bpd >= 24 else 250
    min_n = np.maximum(20 * bars_of_a_day(P), 100) if P.bpd >= 24 else np.full(P.S, 100)
    return _past_quantiles(v, np.asarray(qs, dtype=np.float64), P.bpd, past, every, min_n)


@one_at_a_time
@njit(parallel=True, cache=True)
def _events(v, th, up, ok, w, lag, block, cv, cth, cup, use_c):
    """First bar beyond the past-only level, then wait until the holding time ends. One list per column."""
    T, S = v.shape
    cap = T // max(1, w) + 1
    tt = np.empty((S, cap), dtype=np.int64)
    nn = np.zeros(S, dtype=np.int64)
    for i in prange(S):
        t, m = 0, 0
        while t < T - w - lag:
            b = t // block
            x, h = v[t, i], th[b, i]
            hit = (x > h) if up else (x < h)
            if hit and use_c:
                y, g = cv[t, i], cth[b, i]
                hit = (y > g) if cup else (y < g)
            if hit and ok[t + lag, i]:
                tt[i, m] = t
                m += 1
                t += w
            else:
                t += 1
        nn[i] = m
    return tt, nn


@one_at_a_time
@njit(parallel=True, cache=True)
def _codes(v, lo, hi, block):
    """+1 / -1 / 0: the state is in its past-only outer third (high / low) or not."""
    T, S = v.shape
    out = np.zeros((T, S), dtype=np.int8)
    for i in prange(S):
        for t in range(T):
            b = t // block
            if v[t, i] > hi[b, i]:
                out[t, i] = 1
            elif v[t, i] < lo[b, i]:
                out[t, i] = -1
    return out


@njit(cache=True, nogil=True)
def _thin(t, i, c, want, w, last_t):
    """Keep hits whose second state has code ``want``; then one trade at a time."""
    a = np.empty(t.size, dtype=np.int64)
    b = np.empty(t.size, dtype=np.int64)
    m, free, cur = 0, 0, -1
    for k in range(t.size):
        if i[k] != cur:
            cur, free = i[k], 0
        if t[k] < free or t[k] >= last_t or (want != 0 and c[k] != want):
            continue
        a[m], b[m] = t[k], i[k]
        m += 1
        free = t[k] + w
    return a[:m], b[:m]


def _flat(tt: np.ndarray, nn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.repeat(np.arange(nn.size), nn)
    t = np.concatenate([tt[j, : nn[j]] for j in range(nn.size)]) if nn.sum() else np.zeros(0, dtype=np.int64)
    return t.astype(np.int64), i.astype(np.int64)


@njit(cache=True, nogil=True)
def _group_sum(C, ok, e, n, w, lag):
    """Sum of the target in [t+lag, t+lag+w), for every bar t; ``e`` = optional sign per bar."""
    out = np.zeros(n)
    sg = e.size > 0
    for t in range(n):
        a = min(t + lag, n)
        b = min(a + w, n)
        q = min(a, n - 1)
        x = 0.0
        for i in range(C.shape[1]):
            if ok[q, i]:
                x += (C[b, i] - C[a, i]) * (e[t, i] if sg else 1.0)
        out[t] = x
    return out


@njit(cache=True, nogil=True)
def _coin_day(t, i, C, w, lag, bpd, d0, d1, S):
    """Sum of the target over [t+lag, t+lag+w) per day. Windows that leave [d0, d1) are dropped.
    A trade longer than one day is booked day by day: booked on its entry day it would share days with later trades, and
    the days would not be separate evidence."""
    A = np.zeros((S, d1 - d0))
    N = np.zeros((S, d1 - d0))
    lo, hi = d0 * bpd, d1 * bpd
    for k in range(t.size):
        a = t[k] + lag
        if t[k] < lo or a + w > hi:
            continue
        d = t[k] // bpd - d0
        if w > bpd:
            for q in range(a, a + w):
                A[i[k], q // bpd - d0] += C[q + 1, i[k]] - C[q, i[k]]
        else:
            A[i[k], d] += C[a + w, i[k]] - C[a, i[k]]
        N[i[k], d] += 1.0
    return A, N


# ---------------------------------------------------------------------------
# whole-day sign flips
# ---------------------------------------------------------------------------
def _unit(D: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.sqrt((D * D).sum(axis, keepdims=True))
    few = (D != 0).sum(axis, keepdims=True) < MIN_DAYS_ACTIVE
    return np.where(few | (n <= 0), 0.0, D / np.where(n > 0, n, 1.0)).astype(np.float32)


def _fair(t: np.ndarray, n) -> np.ndarray:
    """Make scores of rules with few and with many active days comparable.

    sum(x) / sqrt(sum(x^2)) can never be larger than sqrt(n): a perfect rule with 32 active days stops at 5.7, near the
    level that chance reaches over a million rules. This is the same number on the scale of a normal score (Student t with
    n - 1 degrees of freedom, Wallace's formula). The same change is applied to the sign-flipped copies, so the test stays exact."""
    n = np.maximum(np.asarray(n, dtype=np.float32), 2.0)
    q = np.minimum(t * t / n, np.float32(1.0 - 1e-6))
    return (np.sign(t) * np.sqrt(-(n - 1.0) * np.log1p(-q)) * (8.0 * n - 7.0) / (8.0 * n - 5.0)).astype(np.float32)


def _against_same_slot(M: np.ndarray, week: np.ndarray) -> np.ndarray:
    """Special days (month end, gotobi) against the same clock time on the other days of the same kind (weekday or weekend).

    Without this step the normal picture of a market open looks like an effect of the date."""
    M = M.copy()
    for k in (week, ~week):
        if k.any():
            on = M[k] != 0
            M[k] = np.where(on, M[k] - M[k].sum(0) / np.maximum(on.sum(0), 1), 0.0)
    return M


def _signs(nd: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, (nd, B)).astype(np.float32) * 2.0 - 1.0


def _p_max(mx: np.ndarray, x: float) -> float:
    """Tail probability of the largest score: the plain count, and a Gumbel tail beyond the simulated range."""
    e = (1.0 + float((mx >= x).sum())) / (1.0 + mx.size)
    if e > 5.0 / mx.size:
        return e
    b = float(mx.std()) * math.sqrt(6.0) / math.pi + 1e-12
    return float(max(-math.expm1(-math.exp(-(x - (float(mx.mean()) - 0.5772 * b)) / b)), 1e-12))


def _flip_p(D: np.ndarray, B: int, seed: int) -> tuple[float, float]:
    """One-sided whole-day flip test of one rule: (t, p). Beyond the simulated range a normal tail is used,
    never smaller than 0.2 / B."""
    u = _unit(D[None])[0]
    t = float(u.sum())
    if not np.any(u):
        return 0.0, 1.0
    k = int((u @ _signs(u.size, B, seed) >= t - 1e-9).sum())
    return t, max((1.0 + k) / (1.0 + B) if k else 0.5 * math.erfc(t / math.sqrt(2.0)), 0.2 / B)


@dataclass
class _Rule:
    """A candidate: how to rebuild its events, and where it was seen."""

    family: str
    prog: dict
    target: str
    sign: float
    t: float
    p: float


class ExactScanner(MoreMixin):
    """Holds the market, the targets and the menus. One instance per scan."""

    def __init__(self, P: Panel, cfg: EngineConfig, split: int | None = None):
        self.P, self.cfg = P, cfg
        self.warm = min(20 if P.bpd >= 24 else 100, P.nd // 4)
        self.cut = int(split) if split is not None else self.warm + (P.nd - self.warm) * 2 // 3
        self.end = P.nd
        self.ok = np.isfinite(P.Z)
        self._ev: dict[tuple, tuple] = {}
        self.lag = int(cfg.exact_entry_lag)
        self._C: dict[str, np.ndarray] = {}
        self._G: dict[str, np.ndarray] = {}
        self.block = 5 * P.bpd
        self._dm = local()                     # the last matrix of each thread
        self.sv: dict[str, np.ndarray] = {}
        self.th: dict[str, np.ndarray] = {}
        daily = DAILY_MENU_LEVELS if P.bpd < 288 else ()
        self.menu_levels = sorted(set(cfg.exact_levels) | set(daily), reverse=True)
        lv = self.menu_levels[::-1]
        self.qs = np.array(lv + [1 - x for x in lv] + [1 / 3, 2 / 3])
        self.info = {"rules_tested": 0, "blocks": {}}

    # -- targets ------------------------------------------------------------
    def G(self, target: str) -> np.ndarray:
        if target not in self._G:
            P = self.P
            Z, NU = (P.F, P.NUF) if target == "FLOW" else (P.Z, P.NU)
            g = _score(Z, NU, "VOL" if target == "VOL" else "LOC")
            if target != "OUT":
                g = g.astype(np.float64)
            a, b = self.warm * P.bpd, self.cut * P.bpd
            fin = np.isfinite(Z)
            # Drift is not a rule, so each part loses its own mean. The mean of the search part must not be used in the
            # check: with a short history it is far off, and every long holding time would collect the difference.
            g = np.where(fin, g, 0.0)
            for q in (slice(a, b), slice(b, len(g))):
                g[q] = np.where(fin[q], g[q] - g[q].sum(0) / np.maximum(fin[q].sum(0), 1), 0.0)
            self._G[target] = g
        return self._G[target]

    def C(self, target: str) -> np.ndarray:
        if target not in self._C:
            self._C[target] = _cum(self.G(target))
        return self._C[target]

    # -- state rules --------------------------------------------------------
    def load_state(self, nm: str) -> None:
        if nm not in self.sv:
            self.sv[nm] = state_value(self.P, nm)
            self.th[nm] = past_quantiles(self.P, self.sv[nm], self.qs)

    def _th(self, nm: str, side: str, level: float) -> np.ndarray:
        q = level if side == "lower" else 1.0 - level
        return self.th[nm][:, :, int(np.argmin(np.abs(self.qs - q)))]

    def state_events(self, prog: dict) -> tuple[np.ndarray, np.ndarray]:
        nm = prog["state"]
        c = prog.get("cond")
        key = (nm, prog["side"], prog["level"], prog["w_post"], tuple(c.values()) if c else None)
        if key in self._ev:
            return self._ev[key]
        z0 = np.zeros((1, 1), np.float32)
        w = int(prog["w_post"])
        if c:                                  # hits of the first state are listed once, then thinned per second state
            hk = ("hits", nm, prog["side"], prog["level"])
            if hk not in self._ev:
                self.load_state(nm)
                self._ev[hk] = _flat(*_events(self.sv[nm], self._th(nm, prog["side"], prog["level"]), prog["side"] == "upper",
                                              self.ok, 1, self.lag, self.block, z0, z0, False, False))
            t, i = self._ev[hk]
            return _thin(t, i, self.code(c["state"])[t, i], 1 if c["side"] == "upper" else -1, w, self.ok.shape[0] - w - self.lag)
        self.load_state(nm)
        tt, nn = _events(self.sv[nm], self._th(nm, prog["side"], prog["level"]), prog["side"] == "upper", self.ok,
                         w, self.lag, self.block, z0, z0, False, False)
        out = _flat(tt, nn)
        if out[0].size < 300_000:
            self._ev[key] = out
        return out

    def code(self, nm: str) -> np.ndarray:
        key = f"_code_{nm}"
        if key not in self.sv:
            self.load_state(nm)
            self.sv[key] = _codes(self.sv[nm], self._th(nm, "lower", 1 / 3), self._th(nm, "upper", 1 / 3), self.block)
        return self.sv[key]

    def state_menu(self) -> list[dict]:
        cfg, P = self.cfg, self.P
        nms = state_names(P, menu_windows(P))
        ws = menu_holds(P, cfg.exact_wposts)
        out = []
        for nm in nms:
            for lv in self.menu_levels:
                for sd in ("upper", "lower"):
                    out += [{"state": nm, "side": sd, "level": float(lv), "w_post": int(w)} for w in ws]
        if cfg.exact_order >= 2:
            base = [p for p in out if p["level"] <= cfg.exact_pair_level]
            out += [{**p, "cond": {"state": c, "side": sd, "level": 1 / 3}} for p in base for c in nms
                    if c != p["state"] for sd in ("upper", "lower")]
        return out

    # -- evidence -----------------------------------------------------------
    def day_matrix(self, t, i, target: str, w: int, d0: int, d1: int, e=None):
        """(day sums, day counts). ``e`` optional sign per event."""
        C = self.C(target)
        if e is None:
            return _coin_day(t, i, C, int(w), self.lag, self.P.bpd, d0, d1, self.P.S)
        A = np.zeros((self.P.S, d1 - d0))
        N = np.zeros_like(A)
        for sg in (1.0, -1.0):
            m = e == sg
            a, n = _coin_day(t[m], i[m], C, int(w), self.lag, self.P.bpd, d0, d1, self.P.S)
            A += sg * a
            N += n
        return A, N

    def events_of(self, rule: _Rule):
        """(t, i, e) of any rule over the whole history."""
        p = rule.prog
        if rule.family == "EXACT-STATE":
            t, i = self.state_events(p)
            return t, i, None
        if rule.family in MORE:
            return self.more_events(rule)
        P = self.P
        n = P.nd * P.bpd
        if rule.family == "EXACT-CYCLE":
            tk = np.arange(int(p["phase_bar"]), n, int(p["period_bars"]))
        else:
            tk = self._clock_ticks(p["zone"], p["days"])[:, int(p["slot_bar"])]
            tk = tk[tk >= 0]
        tk = tk[tk + self.lag < n]
        t = np.repeat(tk, P.S)
        i = np.tile(np.arange(P.S), tk.size)
        k = self.ok[t + self.lag, i]
        t, i = t[k], i[k]
        T_ = int(p.get("trend_bars", 0))
        if not T_:
            return t, i, None
        e = self._trend_sign(T_)[t, i]
        k = e != 0
        return t[k], i[k], e[k].astype(np.float64)

    # -- time rules ---------------------------------------------------------
    def _trend_sign(self, T_: int) -> np.ndarray:
        key = f"_e{T_}"
        if key not in self.sv:
            r = np.clip(np.nan_to_num(self.P.r), -5000, 5000)
            v = _back(r, T_)
            self.sv[key] = np.sign(np.nan_to_num(v)).astype(np.int8)
        return self.sv[key]

    def _calendar(self, zone: str):
        """(bar index per local day and slot, local day flags)."""
        key = f"_cal_{zone}"
        if key not in self.sv:
            P = self.P
            loc = pd.to_datetime(P.ts_sec[: P.nd * P.bpd], unit="s", utc=True)
            if zone != "UTC":
                loc = loc.tz_convert(ZONES[zone]).tz_localize(None).tz_localize("UTC")
            sec = to_epoch_sec(loc)
            day = sec // 86_400
            day = day - day[0]
            slot = (sec % 86_400) // P.step_sec
            ix = np.full((int(day[-1]) + 1, P.bpd), -1, dtype=np.int64)
            ix[day, slot] = np.arange(sec.size)
            d = pd.to_datetime((sec[0] // 86_400 + np.arange(ix.shape[0])) * 86_400, unit="s", utc=True)
            dow, dom = np.asarray(d.day_of_week), np.asarray(d.day)
            me = np.asarray((d + pd.Timedelta(days=1)).day == 1)
            wd = dow <= 4
            nxt_bd_month = np.asarray((d + pd.offsets.BDay(1)).month)
            fl = {"all": np.ones(d.size, bool), "Wkday": wd, "MonThu": dow <= 3, "TueThu": (dow >= 1) & (dow <= 3),
                  "MonFri": (dow == 0) | (dow == 4), "MS": dom == 1, "D15": dom == 15, "ME": me,
                  "FIRST_FRIDAY": (dow == 4) & (dom <= 7), "LAST_BUSINESS_DAY": wd & (nxt_bd_month != np.asarray(d.month))}
            fl.update({n: dow == j for j, n in enumerate(DOW)})
            from .families import _gotobi
            fl["GOTOBI"] = _gotobi(d)
            if zone == "UTC" and P.caldays is not None:
                fl["DATED_COL"] = P.caldays[: d.size]
            self.sv[key] = (ix, fl)
        return self.sv[key]

    def _clock_ticks(self, zone: str, days: str) -> np.ndarray:
        ix, fl = self._calendar(zone)
        return np.where(fl[days][:, None], ix, -1)

    def _g(self, target: str, w: int, T_: int = 0) -> np.ndarray:
        """Evidence that starts at each bar and lasts w bars."""
        n = self.P.nd * self.P.bpd
        e = self._trend_sign(T_)[:n] if T_ else np.zeros((0, 0), dtype=np.int8)
        return _group_sum(self.C(target), self.ok, e, n, int(w), int(self.lag))

    # -- search -------------------------------------------------------------
    def _loose(self) -> float:
        return float(self.cfg.exact_search_alpha)

    def search_states(self, target: str) -> list[_Rule]:
        menu = [p for p in self.state_menu() if not (target == "FLOW" and p["state"].startswith("FLOW"))]
        if target == "VOL":
            menu = [p for p in menu if p["state"].startswith(("X_", "DX_"))]
        if not menu:
            return []
        d0, d1 = self.warm, self.cut
        nd, B = d1 - d0, int(self.cfg.exact_flips)
        Sg = _signs(nd, B, int(self.cfg.exact_seed))
        D = np.zeros((len(menu), nd), dtype=np.float32)
        for k, p in enumerate(menu):
            t, i = self.state_events(p)
            D[k] = self.day_matrix(t, i, target, p["w_post"], d0, d1)[0].sum(0)
        U, act = _unit(D), (D != 0).sum(1)
        obs = _fair(U.sum(1), act)
        mx = np.full(B, -np.inf, dtype=np.float32)

        def top(a):
            return np.abs(_fair(U[a : a + 2048] @ Sg, act[a : a + 2048, None])).max(0)

        for x in run_all([partial(top, a) for a in range(0, len(U), 2048)]):
            np.maximum(mx, x, out=mx)
        self.info["rules_tested"] += len(U)
        self.info["searches"] = self.info.get("searches", 0) + 1
        bar = float(np.quantile(mx, 1.0 - self._loose()))
        out = [_Rule("EXACT-STATE", menu[k], target, float(np.sign(obs[k])), float(abs(obs[k])), _p_max(mx, float(abs(obs[k]))))
               for k in np.flatnonzero(np.abs(obs) >= bar)]
        self.info["blocks"][f"EXACT-STATE/{target}"] = {"rules": len(menu), "proposed": len(out), "bar": round(bar, 3)}
        return out

    def _flip_block(self, parts, B, al, fam, target) -> list[_Rule]:
        """parts: independent lists of items (label dict, M (days, k), masks list[(name, day bool)], days). Two passes: null
        maximum, then readout."""
        done = run_all([partial(self._flip_part, items, B) for items in parts])
        mx = np.max([d[0] for d in done], axis=0) if done else np.zeros(B, np.float32)
        keep, tot = [k for d in done for k in d[1]], sum(d[2] for d in done)
        self.info["rules_tested"] += tot
        if not keep:
            return []
        self.info["searches"] = self.info.get("searches", 0) + 1
        bar = float(np.quantile(mx, 1.0 - al))
        out = []
        for v, lab, nm, j in keep:
            if abs(v) >= bar:
                p = {**lab, "days": nm, "slot_bar": j} if fam in ("EXACT-CLOCK", "EXACT-DRIVE") else {**lab, "phase_bar": j}
                out.append(_Rule(fam, p, target, float(np.sign(v)), abs(v), _p_max(mx, abs(v))))
        self.info["blocks"][f"{fam}/{target}"] = {"rules": tot, "proposed": len(out), "bar": round(bar, 3)}
        return out

    def _flip_part(self, items, B):
        mx = np.zeros(B, np.float32)
        keep, tot = [], 0
        for lab, M, masks, nd in items:
            Sg = _signs(nd, B, int(self.cfg.exact_seed))
            M = M.astype(np.float32)
            M2 = M * M
            for nm, fl in masks:
                f = np.asarray(fl, dtype=np.float32)
                if f.sum() < MIN_DAYS_ACTIVE:
                    continue
                den = np.sqrt(f @ M2)
                act = (M != 0)[fl].sum(0)
                good = (den > 0) & (act >= MIN_DAYS_ACTIVE)
                if not good.any():
                    continue
                iv = np.where(good, 1.0 / np.where(den > 0, den, 1.0), 0.0).astype(np.float32)
                T = np.abs(Sg[fl].T @ M[fl]) * iv
                k = T > 2.0                                       # only large scores can be the maximum; the rest is not needed
                T[~k] = 0.0
                T[k] = _fair(T[k], act[np.nonzero(k)[1]])
                tn = T.max(1)
                np.maximum(mx, tn, out=mx)
                to = _fair((f @ M) * iv, act)
                tot += int(good.sum())
                for j in np.argsort(-np.abs(to))[:6]:
                    keep.append((float(to[j]), lab, nm, int(j)))
        return mx, keep, tot

    def _day_shape(self, w: int) -> np.ndarray:
        """Rival for clock tests on volatility and flow: the normal shape of a day. Smooth waves plus the three trading
        sessions (level, decay after the open, rise before the close), summed over the same w-bar window."""
        key = f"_shape_{w}"
        if key not in self.sv:
            P, b = self.P, self.P.bpd
            n = P.nd * b
            ts = pd.DatetimeIndex(pd.to_datetime(P.ts_sec[:n], unit="s", utc=True))
            x = 2 * np.pi * (np.arange(n) % b) / b
            cols = [f(k * x) for k in range(1, min(int(self.cfg.exact_day_harmonics), b // 6) + 1) for f in (np.sin, np.cos)]
            for zone, a, z in SESSIONS:
                loc = ts.tz_convert(zone)
                m = np.asarray(loc.hour * 60 + loc.minute, dtype=np.float64)
                week = np.asarray(loc.day_of_week) < 5
                for day in (week, ~week):
                    on = day & (m >= a) & (m < z)
                    cols.append(on * 1.0)
                    for tau in (20.0, 60.0, 180.0):
                        cols += [np.where(on, np.exp(-(m - a) / tau), 0.0), np.where(on, np.exp(-(z - m) / tau), 0.0)]
                    cols += [np.where(day & (m >= z), np.exp(-(m - z) / 45.0), 0.0), np.where(day & (m < a), np.exp(-(a - m) / 45.0), 0.0)]
            wk = np.asarray(ts.day_of_week) >= 5
            cols += [np.where(wk, c, 0.0) for c in cols[:6]]
            C = _cum(np.column_stack(cols))
            t = np.minimum(np.arange(n) + self.lag, n)
            self.sv[key] = (C[np.minimum(t + w, n)] - C[t]).astype(np.float32)
        return self.sv[key]

    def _near_edge(self, w: int, margin: int = 90) -> np.ndarray:
        """True where a w-bar window touches the 90 minutes before or after a market open or close."""
        key = f"_edge_{w}"
        if key not in self.sv:
            n = self.P.nd * self.P.bpd
            ts = pd.DatetimeIndex(pd.to_datetime(self.P.ts_sec[:n], unit="s", utc=True))
            near = np.zeros(n, dtype=bool)
            for zone, a, z in SESSIONS:
                loc = ts.tz_convert(zone)
                m = np.asarray(loc.hour * 60 + loc.minute)
                for e in (a, z):
                    near |= np.abs(m - e) <= margin
            c = np.r_[0, np.cumsum(near)]
            t = np.minimum(np.arange(n) + self.lag, n)
            self.sv[key] = c[np.minimum(t + w, n)] > c[t]
        return self.sv[key]

    def _sharp(self, g: np.ndarray, w: int, d0: int, d1: int) -> np.ndarray:
        """Volatility or flow evidence of days d0..d1 (days, slots) without the level of the day and without the normal
        shape of a day. Busy market opens are not a finding: only a change that this rival cannot explain is one."""
        b = self.P.bpd
        h = g[d0 * b : d1 * b].copy()
        h[max(0, h.size - w - self.lag) :] = 0.0
        h = h.reshape(-1, b)
        on = h != 0
        level = lambda q: np.where(on, q - q.sum(1, keepdims=True) / np.maximum(on.sum(1, keepdims=True), 1), 0.0)
        h = level(h)
        if b >= 24 and int(self.cfg.exact_day_harmonics) > 0 and on.any():
            X = self._day_shape(w)[d0 * b : d1 * b] * on.ravel()[:, None]
            G = (X.T @ X).astype(np.float64)
            G[np.diag_indices_from(G)] += 1e-3 * np.trace(G) / len(G)
            h = np.where(on, h - (X @ np.linalg.solve(G, X.T @ h.ravel())).reshape(h.shape), 0.0)
            h = level(h)
        return h

    def search_clocks(self, target: str) -> list[_Rule]:
        P, cfg = self.P, self.cfg
        if P.bpd < 2:
            return []
        n1 = self.cut * P.bpd
        ws = tuple(sorted({max(1, round(w * P.bpd / 288)) for w in cfg.exact_clock_wposts}))
        trends = (0,) if target in ("VOL", "FLOW") else (0,) + tuple(sorted({max(1, round(w * P.bpd / 288)) for w in TREND_WINDOWS}))

        def items(w):
            for T_ in trends:
                g = self._g(target, w, T_)
                g[max(0, n1 - w - self.lag):] = 0.0
                g[: self.warm * P.bpd] = 0.0
                if target in ("VOL", "FLOW"):
                    g[self.warm * P.bpd : n1] = self._sharp(g, w, self.warm, self.cut).ravel()
                for zone in cfg.cs_zones:
                    ix, fl = self._calendar(zone)
                    M = np.where(ix >= 0, g[np.maximum(ix, 0)], 0.0)
                    nd = min(M.shape[0], self.cut + 1)
                    M = M[:nd]
                    lab, sets = {"zone": zone, "w_post": int(w), "trend_bars": int(T_)}, [(k, v[:nd]) for k, v in fl.items()]
                    if target in ("VOL", "FLOW"):
                        yield lab, _against_same_slot(M, fl["Wkday"][:nd]), [q for q in sets if q[0] not in DAILY], nd
                        sets = [q for q in sets if q[0] in DAILY]
                    if target == "VOL" and 24 <= P.bpd < 96:   # bars too coarse to tell a daily event from the normal day
                        continue
                    if target == "VOL" and P.bpd >= 96:   # every market is busy around opens and closes: never a finding
                        e = np.where(ix[:nd] >= 0, self._near_edge(w)[np.maximum(ix[:nd], 0)], False).mean(0) > 0.1
                        M = np.where(e[None], 0.0, M)
                    yield lab, M, sets, nd

        return self._flip_block([items(w) for w in ws], int(cfg.exact_flips), self._loose(), "EXACT-CLOCK", target)

    def search_cycles(self, target: str) -> list[_Rule]:
        P, cfg = self.P, self.cfg
        if P.bpd != 288:
            return []
        from .families import PERIODS
        n1, nd = self.cut * P.bpd, self.cut
        day = np.arange(n1) // P.bpd

        def items(w):
            g = self._g(target, w)[:n1].copy()
            g[max(0, n1 - w - self.lag):] = 0.0
            g[: self.warm * P.bpd] = 0.0
            h = g.reshape(nd, P.bpd)
            if target in ("VOL", "FLOW"):
                h = h - h.mean(1, keepdims=True)
            h[self.warm:] -= h[self.warm:].mean(0, keepdims=True)      # the daily clock profile is not a cycle
            h[: self.warm] = 0.0
            g = h.ravel()
            for per in PERIODS:
                M = np.bincount(day * per + np.arange(n1) % per, weights=g, minlength=nd * per).reshape(nd, per)
                yield {"period_bars": int(per), "w_post": int(w)}, M, [("all", np.ones(nd, bool))], nd

        return self._flip_block([items(w) for w in CYCLE_WPOST], min(200, int(cfg.exact_flips)), self._loose(), "EXACT-CYCLE", target)

    # -- candidate list -----------------------------------------------------
    def distinct(self, cands: list[_Rule]) -> list[_Rule]:
        """Strongest first. A later rule must still be strong after the effects of the earlier rules are taken out."""
        P, out = self.P, []
        done: dict[str, np.ndarray] = {}          # explained effect per bar
        base: dict[str, np.ndarray] = {}
        for c in sorted(cands, key=lambda c: (c.p, -c.t)):
            if len(out) >= int(self.cfg.exact_max_rules):
                break
            t, i, e = self.events_of(c)
            if not t.size:
                continue
            w, tg = int(c.prog["w_post"]), c.target
            if tg not in base:
                base[tg] = self.C(tg)
                done[tg] = np.zeros((P.Z.shape[0], P.S), dtype=np.float32)
            elif any(q.target == tg for q in out):
                D = self.evidence(c, t, i, e, self.warm, self.cut)
                left = float(_unit(D[None])[0].sum())
                if left < 3.0:
                    continue
                if float(_fair(np.float32(left), int((D != 0).sum()))) < ECHO * c.t:
                    continue                       # most of its strength came from an earlier rule: the same effect in other words
            k = (t >= self.warm * P.bpd) & (t + self.lag + w <= self.cut * P.bpd)
            if k.sum() < 10:
                continue
            C = self._C[tg]
            sg = e[k] if e is not None else np.ones(int(k.sum()))
            eff = float((sg * (C[t[k] + self.lag + w, i[k]] - C[t[k] + self.lag, i[k]])).mean()) / w
            out.append(c)
            hit = np.zeros(done[tg].shape, dtype=np.float32)
            ee = e if e is not None else np.ones(t.size)
            for q in range(w):
                hit[np.minimum(t + self.lag + q, len(hit) - 1), i] = eff * ee
            done[tg] += hit
            self._C[tg] = base[tg] - _cum(done[tg])
        for tg, C in base.items():
            self._C[tg] = C
        return out

    def _centred_ticks(self, c: _Rule, t, d0: int, d1: int) -> np.ndarray:
        """Day evidence of a clock or cycle rule on volatility or flow, against the level of the same day.

        A calm or wild week moves all bars of many days together. Without this step the days are not separate
        evidence, and a level error looks like a clock effect."""
        b, w = self.P.bpd, int(c.prog["w_post"])
        h = self._sharp(self._g(c.target, w), w, d0, d1)
        on = h != 0
        if c.family == "EXACT-CYCLE":                          # the daily clock profile is not a cycle
            h = np.where(on, h - h.sum(0, keepdims=True) / np.maximum(on.sum(0, keepdims=True), 1), 0.0)
        if c.family == "EXACT-CLOCK" and c.prog["days"] not in DAILY:
            ix, fl = self._calendar(c.prog["zone"])
            a = ix[:, int(c.prog["slot_bar"])]
            m = (a >= d0 * b) & (a < d1 * b)
            h.ravel()[a[m] - d0 * b] = _against_same_slot(h.ravel()[a[m] - d0 * b][:, None], fl["Wkday"][m])[:, 0]
        k = np.unique(t)
        k = k[(k >= d0 * b) & (k < d1 * b)] - d0 * b
        return c.sign * np.bincount(k // b, h.ravel()[k], minlength=d1 - d0)

    def evidence(self, c: _Rule, t, i, e, d0: int, d1: int) -> np.ndarray:
        if c.family in ("EXACT-CLOCK", "EXACT-CYCLE") and c.target in ("VOL", "FLOW") and e is None:
            return self._centred_ticks(c, t, d0, d1)
        if c.family in MORE:
            return self.more_evidence(c, t, i, e, d0, d1)
        return (c.sign * self.day_matrix(t, i, c.target, int(c.prog["w_post"]), d0, d1, e)[0]).sum(0)

    def levels(self, cands: list[_Rule], tries: int = 1) -> np.ndarray:
        """Level of the final check for each candidate, set by its own search evidence only.

        Two-stage test with one fixed error budget ``exact_alpha``. With q = searches * search p-value, a rule may use the
        level min(cap, c / q): strong search evidence gets an easier check, weak evidence a harder one. The budget covers
        ALL candidates of ALL K searches together: in a search without any effect the expected number of candidates with a
        p-value below u is at most u / (1 - a / 2) for u up to the loose cut a, so the expected number of false claims is
        c * (1 + ln(K * a * cap / c)) / (1 - a / 2), and c is set to make this equal to the budget. Because the sum is
        already paid here, the number of candidates needs no second correction."""
        cfg = self.cfg
        cap, al = float(cfg.exact_confirm_cap) / tries, float(cfg.exact_alpha) / tries
        a = min(self._loose(), float(cfg.exact_search_p))
        K = max(1, self.info.get("searches", 1))
        al *= 1.0 - a / 2
        if al >= cap or K * a * cap <= al:
            return np.full(len(cands), cap)
        lo, hi = 1e-12, al
        for _ in range(100):
            c = math.sqrt(lo * hi)
            lo, hi = (c, hi) if c * (1.0 + math.log(K * a * cap / c)) < al else (lo, c)
        q = np.array([K * max(r.p, 1e-300) for r in cands])
        return np.minimum(cap, lo / np.maximum(q, 1e-300))

    def confirm(self, cands: list[_Rule]) -> list[dict]:
        d0, d1 = self.cut, self.end
        B = 20_000
        rows = []
        for j, c in enumerate(cands):
            t, i, e = self.events_of(c)
            D = self.evidence(c, t, i, e, d0, d1)
            tc, p = _flip_p(D, B, 7_000 + j)
            h = D.size // 2
            rows.append({"t": tc, "p": p, "halves": [float(D[:h].sum()), float(D[h:].sum())], "ev": (t, i, e)})
        for r, lv in zip(rows, self.levels(cands)):
            r["level"] = float(lv)
            r["ok"] = bool(r["p"] <= lv and min(r["halves"]) > 0.0)
        k = int(self.cfg.own_tries)
        if k > 1:                                          # other own columns were tried on these prices: such a rule must be rarer
            for c, r, lv in zip(cands, rows, self.levels(cands, k)):
                if own_column(c.prog):
                    r["counted"] = {"tries": k, "p_counted": min(1.0, float(r["p"]) * k), "holds_after_counting": bool(r["p"] <= lv)}
        return rows

    def economics(self, c: _Rule, t, i, e, d0: int, d1: int, lag: int | None = None) -> dict:
        """Return per trade in bp, equal money per trade, before cost."""
        lag = self.lag if lag is None else lag
        w, b = int(c.prog["w_post"]), self.P.bpd
        k = (t >= d0 * b) & (t + lag + w <= d1 * b)
        t, i = t[k], i[k]
        sg = c.sign * (e[k] if e is not None else 1.0)
        if not t.size:
            return {"trades": 0, "bp_per_trade": None, "bp_any_time": None, "trades_per_day": 0.0}
        if "RAW" not in self._C:
            self._C["RAW"] = _cum(outright_returns(self.P))
        C = self._C["RAW"]
        x = sg * (C[t + lag + w, i] - C[t + lag, i])
        d = t // b - d0
        n, g = np.bincount(d, minlength=d1 - d0), np.bincount(d, x, minlength=d1 - d0)
        mu = float(x.mean())
        big = big_move_trades(self.P, i, t + lag, w)
        bars = int(np.isfinite(self.P.r[d0 * b:d1 * b]).sum())                      # the same trade at any time: average move of all bars
        drift = float((C[d1 * b] - C[d0 * b]).sum()) / max(1, bars) * w * float(np.mean(sg))
        return {"trades": int(t.size), "bp_per_trade": mu, "bp_any_time": drift, "se_bp": float(np.sqrt(((g - mu * n) ** 2).sum()) / n.sum()),
                "trades_per_day": float(t.size / max(1, d1 - d0)), **({"big_move_trades": big} if big else {})}

    # -- run ----------------------------------------------------------------
    def run(self) -> dict:
        cfg, P = self.cfg, self.P
        cands: list[_Rule] = []
        for tg in cfg.exact_targets:
            if tg == "FLOW" and P.F is None:
                continue
            if "EXACT-STATE" in cfg.exact_families:
                cands += self.search_states(tg)
            if "EXACT-CLOCK" in cfg.exact_families:
                cands += self.search_clocks(tg)
            if "EXACT-CYCLE" in cfg.exact_families:
                cands += self.search_cycles(tg)
            if "EXACT-DRIVE" in cfg.exact_families and tg != "VOL":
                cands += self.search_drives(tg)
            if "EXACT-SIGNED" in cfg.exact_families and tg != "VOL":
                cands += self.search_signed(tg)
        # one market has no second witness: background habits (busy flow, bounce) can look like rules, so it needs more proof
        cands = [c for c in cands if c.p <= float(cfg.exact_search_p) and not (c.family in ("EXACT-STATE", "EXACT-SIGNED") and c.target == "FLOW")]
        picks = self.distinct(cands)
        rows = self.confirm(picks)
        acc, log = [], []
        for c, r in zip(picks, rows):
            item = self.to_item(c, r)
            log.append({"family": c.family, "program": item["program"], "p_search": c.p, "p_confirm": r["p"],
                        "t_confirm": r["t"], "kept": r["ok"], "t_search": c.t, "sign": c.sign, "level": r["level"],
                        "halves": r["halves"]})
            if r["ok"]:
                acc.append({**item, **r.get("counted", {})})
        self.info.update(candidates=log, search_days=[self.warm, self.cut], confirm_days=[self.cut, self.end])
        return {"accepted": acc, "info": self.info}

    def to_item(self, c: _Rule, r: dict) -> dict:
        P = self.P
        t, i, e = r["ev"]
        sfx = "+" if c.sign > 0 else "-"
        prog = {**c.prog, "kernel": c.target + sfx, "target": c.target, "entry_lag": self.lag}
        if P.step_sec != 300:
            prog["bar_minutes"] = P.step_sec // 60
        if "slot_bar" in prog and P.bpd > 1:
            mins = (int(prog["slot_bar"]) * P.step_sec + int(P.ts_sec[0]) % P.step_sec) // 60
            prog["slot"] = f"{mins // 60:02d}:{mins % 60:02d}"
        k = t >= self.warm * P.bpd
        out = {
            "family": c.family, "program": prog, "sign": float(c.sign),
            "G": float(max(0.0, r["t"]) ** 2 / (2 * LN2)), "p": float(r["p"]), "p_search": float(c.p),
            "t_search": float(c.t), "t_confirm": float(r["t"]), "n_events": int(k.sum()),
        }
        if c.target == "PRICE":
            out["economics"] = {"search": self.economics(c, t, i, e, self.warm, self.cut),
                                "confirm": self.economics(c, t, i, e, self.cut, self.end),
                                "all": self.economics(c, t, i, e, self.warm, self.end),
                                "all_one_bar_later": self.economics(c, t, i, e, self.warm, self.end, self.lag + 1)}
        return out


def own_column(program: dict) -> bool:
    """True for a rule that looks at a column of the user."""
    return any(isinstance(v, str) and v.startswith(("X_", "DX_")) for q in (program, program.get("cond") or {}) for v in q.values())


def rule_from_item(item: dict) -> _Rule:
    """Rebuild a rule from its JSON form."""
    p = dict(item["program"])
    return _Rule(item["family"], p, str(p.get("target", "PRICE")), float(item.get("sign", 1.0)), 0.0, 1.0)


def episode_bars_exact(P: Panel, cfg: EngineConfig, item: dict, s: MarketStream) -> np.ndarray:
    """Bars of the stream that a rule covers."""
    sc = ExactScanner(P, cfg)
    c = rule_from_item(item)
    t = sc.events_of(c)[0] + int(c.prog.get("entry_lag", 0))
    sec = np.unique((t[:, None] + np.arange(int(c.prog["w_post"]))).ravel())
    sec = P.ts_sec[sec[sec < P.ts_sec.size]]
    k = np.searchsorted(s.ts_sec, sec)
    k = k[k < s.ts_sec.size]
    return np.unique(k)


def day_evidence(P: Panel, cfg: EngineConfig, item: dict, split: int | None = None) -> np.ndarray:
    """Evidence per day of one accepted rule over the whole history (used for start/stop dating)."""
    sc = ExactScanner(P, cfg, split=split)
    c = rule_from_item(item)
    t, i, e = sc.events_of(c)
    return sc.evidence(c, t, i, e, 0, P.nd)

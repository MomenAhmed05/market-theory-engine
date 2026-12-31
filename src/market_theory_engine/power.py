"""What could the search have missed in this file?

Patterns of known size are planted in copies of the user's own data and the real search runs on every copy. The answer is the
size that it finds in 80% of the copies. In each copy the sign of whole days is drawn again. This removes every pattern that has
a direction (clock times, weekdays, a trend) and keeps the volatility, the fat tails, the gaps and the length of the file.
"""

from __future__ import annotations

from functools import partial
import math

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .config import EngineConfig
from .discovery import exact
from .discovery.pipeline import s2_search_confirm
from .discovery.program import episode_bars
from .parallel import cores, one_blas_thread, run_all
from .stream import build_stream, infer_bar_steps

SHARE = 0.80
HOLD_MINUTES = 15
_SIZES = np.log(np.geomspace(2.0, 80.0, 150))                # in normal errors of the mean trade
_SLOPES = np.array([2.0, 3.0, 4.5, 6.5])


def _copy(frame: pd.DataFrame, g: np.random.Generator, on: np.ndarray, bp: float, hold: int) -> pd.DataFrame:
    """The table with new signs for whole days and a pattern of ``bp`` per trade on the bars ``on``."""
    f = frame.copy()
    ts = pd.DatetimeIndex(f["ts"])
    _, day = np.unique(ts.normalize().asi8, return_inverse=True)
    s = g.choice([-1.0, 1.0], int(day.max()) + 1)[day]
    r = np.log1p(f["ret"].to_numpy(dtype=float)) * s
    r[on] += bp / 1e4 / hold
    old, new = f["close"].to_numpy(dtype=float), 100.0 * np.exp(np.cumsum(np.nan_to_num(r)))
    new[~np.isfinite(old)] = np.nan
    if all(c in f for c in ("open", "high", "low")):
        o, h, w = (f[c].to_numpy(dtype=float) / old for c in ("open", "high", "low"))
        up = s > 0
        f["open"], f["high"], f["low"] = new * np.where(up, o, 1 / o), new * np.where(up, h, 1 / w), new * np.where(up, w, 1 / h)
    f["close"], f["ret"], f["flow"] = new, np.expm1(r), f["flow"].to_numpy(dtype=float) * s
    return f


def _found(res: dict, s, cfg: EngineConfig, on: np.ndarray) -> bool:
    """True when a confirmed calendar rule lies on the planted bars: at least half of its bars, below one day give or take one bar."""
    n, P = s.ts.size, None
    near = np.zeros(n + 2, dtype=bool)
    at = np.searchsorted(s.ts_sec, on)
    for q in (1,) if s.bar_steps >= 288 else (0, 1, 2):
        near[at + q] = True
    near = near[1:-1]
    for x in res["accepted"]:
        if x["family"] == "CLOCK-LOC":
            b = episode_bars(s, x, cond_set=cfg.cond_set)
        elif x["family"] in ("EXACT-CLOCK", "EXACT-DRIVE") and x["program"].get("drive", "none") == "none" \
                and str(x["program"].get("kernel", "")).startswith("PRICE"):
            if P is None:
                flat = {k: np.where(s.valid, 1.0, np.nan) for k in ("z", "nu", "mu", "sig")}
                P = exact.build_panel({"market": s}, {"market": {"r": flat, "f": flat}})
            b = exact.episode_bars_exact(P, cfg, x, s)
        else:
            continue
        if b.size and near[b].mean() >= 0.5:
            return True
    return False


def _places(frame: pd.DataFrame, step: int, hold: int, weekday: bool, g: np.random.Generator) -> np.ndarray:
    """Rows of one pattern: one time of day, on every day or on one weekday."""
    ts = pd.DatetimeIndex(frame["ts"])
    ok = np.isfinite(frame["ret"].to_numpy(dtype=float))
    dow = np.asarray(ts.day_of_week)
    if step >= 288:
        days = [d for d in range(7) if (dow == d).mean() > 0.1]
        return np.flatnonzero((dow == g.choice(days)) & ok)
    slot = np.asarray(ts.hour * 12 + ts.minute // 5) // step
    n = np.bincount(slot[ok], minlength=288 // step)
    full = n >= 0.8 * n.max()
    start = np.flatnonzero(np.logical_and.reduce([np.roll(full, -q) for q in range(hold)]))
    start = start[start + hold <= 288 // step]
    a = int(g.choice(start))
    m = (slot >= a) & (slot < a + hold) & ok
    if weekday:
        m &= dow == g.choice([d for d in range(7) if (dow == d).mean() > 0.1])
    return np.flatnonzero(m)


def _one(frame, step, hold, weekday, cfg, seed, size, unit) -> bool:
    g = np.random.default_rng(seed)
    on = _places(frame, step, hold, weekday, g)
    f = _copy(frame, g, on, size * unit * g.choice([-1.0, 1.0]), hold)
    s = build_stream(f, days=None, presample_days=cfg.presample_days, enforce_min_days=False)
    res, _, _ = s2_search_confirm(s, cfg)
    sec = pd.DatetimeIndex(f["ts"].iloc[on]).as_unit("s").asi8
    return _found(res, s, cfg, sec[np.isin(sec, s.ts_sec)])


class _Curve:
    """Chance of a find against the logarithm of the size. Every pair of (size found in 80%, slope) keeps a weight."""

    def __init__(self):
        self.w = np.ones((_SIZES.size, _SLOPES.size)) / (_SIZES.size * _SLOPES.size)

    def add(self, x: float, hit: bool) -> None:
        p = np.clip(ndtr(0.8416 + _SLOPES[None, :] * (x - _SIZES[:, None])), 0.01, 0.99)
        self.w *= p if hit else 1 - p
        self.w /= self.w.sum()

    def at(self, q: float) -> float:
        return float(_SIZES[min(int(np.searchsorted(np.cumsum(self.w.sum(1)), q)), _SIZES.size - 1)])


def detection_limit(frame: pd.DataFrame, config: EngineConfig | None = None, runs: int = 30, n_jobs: int = 1, seed: int = 20261228) -> dict:
    """The size in bp per trade that the search finds in 80% of copies of this prepared table, for each kind of pattern.

    ``runs``: searches for each kind. ``low`` and ``high``: 90% range of the size. The numbers do not depend on ``n_jobs``."""
    cfg = config or EngineConfig()
    step = infer_bar_steps(pd.DatetimeIndex(frame["ts"]))
    hold = 1 if step >= 3 else HOLD_MINUTES // 5 // step
    kinds = [("one weekday", True)] if step >= 288 else [("one time, every day", False), ("one time, one weekday", True)]
    r = np.log1p(frame["ret"].to_numpy(dtype=float))
    sd = 1e4 * float(np.nanstd(np.clip(r, *np.nanpercentile(r, [0.5, 99.5])))) * math.sqrt(hold)
    if not sd > 0:
        raise ValueError("the price never changes")
    ts = pd.DatetimeIndex(frame["ts"])
    out = {"days": int((ts[-1] - ts[0]).days) + 1, "share": SHARE, "runs": int(runs), "hold_minutes": 5 * step * hold, "kinds": []}
    for j, (name, weekday) in enumerate(kinds):
        n = float(np.mean([_places(frame, step, hold, weekday, np.random.default_rng([seed, j, k])).size / hold for k in range(5)]))
        unit, curve, log, k = sd / math.sqrt(max(n, 1.0)), _Curve(), [], 0
        while k < runs:                                           # groups of six, so the plan does not depend on the cores
            m = min(6, runs - k)
            qs = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85) if k == 0 else (0.2, 0.35, 0.5, 0.5, 0.65, 0.8)          # near the size in question
            xs = [curve.at(q) for q in qs[:m]]
            jobs = [partial(_one, frame, step, hold, weekday, cfg, [seed, j, k + i], math.exp(x), unit) for i, x in enumerate(xs)]
            with cores(n_jobs), one_blas_thread():
                hits = run_all(jobs)
            for x, hit in zip(xs, hits):
                curve.add(x, hit)
                log.append([round(math.exp(x) * unit, 3), bool(hit)])
            k += m
            if k >= 12 and not any(hits) and curve.at(0.05) > _SIZES[-1] - 0.7:       # the largest sizes are missed again and again
                break
        lim, lo, hi = (math.exp(curve.at(q)) for q in (0.5, 0.05, 0.95))
        out["kinds"].append({"pattern": name, "bp": lim * unit, "low": lo * unit, "high": hi * unit, "days": round(n), "units": lim,
                             "reached": any(h for _, h in log), "tries": log})
    return out


def days_needed(limit_bp: float, cost_bp: float, days: int) -> int | None:
    """About how many days bring the limit down to the cost: it falls with the square root of the number of trades,
    and somewhat faster in short files, so this is rather too many than too few."""
    return None if not cost_bp or limit_bp <= cost_bp else int(round(days * (limit_bp / cost_bp) ** 2, -1))

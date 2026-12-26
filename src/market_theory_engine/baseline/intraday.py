"""Inputs of the multi-horizon scale model on 60-minute to 4-hour bars (fitted with ``hx.fit``).

On top of the daily model's short and long memory, two things that only intraday bars have:
how large the move was at the same time of day on recent days, and how much was traded compared with what
is usual for that time of day. All spans are counted in days, so one model serves 1-hour and 4-hour bars.
Every row uses earlier bars only (the time of day of the row itself is known in advance).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import hx
from .student_t import t_logpdf_bits

_HEAD = 288          # bars used for the start values of the running averages (fewer when the past is shorter)
_LEAD_BITS = 20.0    # a lead of this many bits in past score moves the share from one half to two thirds
_SHARE_LOW = 0.25    # smallest share of either model
_VOL_CAP = 10.0      # traded volume above ten times its time-of-day norm counts as ten times


@njit(cache=True, nogil=True)
def _slot_past(u: np.ndarray, bins: np.ndarray, lam: float, head: float) -> np.ndarray:
    """out[t] = running average of u over earlier bars with the time of day bins[t]; bins may be longer than u by one."""
    state = np.full(288, head)
    out = np.empty(bins.shape[0])
    for t in range(bins.shape[0]):
        b = bins[t]
        out[t] = state[b]
        if t < u.shape[0]:
            state[b] = lam * state[b] + (1.0 - lam) * u[t]
    return out


def bars_per_day(day: np.ndarray) -> float:
    """Median number of bars on a day, from the bars given (the training past)."""
    n = np.bincount(day - day[0])
    return float(np.median(n[n > 0]))


def features(e: np.ndarray, bins: np.ndarray, volume: np.ndarray, n_day: float, n_train: int) -> np.ndarray:
    """(len(e) + 1, 12 or 14) matrix: row t uses e[0..t-1] and volume[0..t-1]; bins holds one more entry than e.

    Columns: whole past mean of |e|; five running averages of |e|; three of falls; one of rises; two averages of
    |e| at the same time of day; and, where the table has volume, two of the volume against its norm.
    """
    e = np.where(np.isfinite(e), e, 0.0)
    u = np.abs(e)
    head = float(u[: min(_HEAD, n_train)].mean())
    h0 = head + 1e-12
    quarter = max(2.0, round(n_day / 4))
    base = np.r_[head, np.cumsum(u) / np.arange(1, u.size + 1)]
    cols = [base]
    for src, spans in ((u, (1.0, quarter, n_day, 5 * n_day, 22 * n_day)),
                       (np.where(e < 0, u, 0.0) * 2.0, (1.0, quarter, n_day)),
                       (np.where(e > 0, u, 0.0) * 2.0, (n_day,))):
        cols.extend(hx._ewm_past(src, hx._lam(float(s)), h0) for s in spans)
    cols.extend(_slot_past(u, bins, 1.0 - 2.0 / (days + 1.0), head) for days in (5.0, 22.0))
    past = volume[:n_train]
    if np.isfinite(past).mean() > 0.5 and np.nanstd(past) > 0 and (np.nan_to_num(past) > 0).mean() > 0.5:
        v = np.abs(np.where(np.isfinite(volume), volume, 0.0))
        norm = _slot_past(v, bins[: v.size], 1.0 - 2.0 / 23.0, float(v[: min(_HEAD, n_train)].mean()))
        rel = np.minimum(v / np.maximum(norm, 1e-9), _VOL_CAP) * base[:-1]
        cols.extend(hx._ewm_past(rel, hx._lam(float(s)), h0) for s in (1.0, n_day))
    return np.column_stack(cols)


def score(r, mu, sig, nu) -> np.ndarray:
    """Log score in bits of each bar under a Student-t forecast; NaN where there is no forecast."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return t_logpdf_bits((np.asarray(r, float) - mu) / sig, nu) - np.log2(sig)


def share(new: np.ndarray, old: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Share of the new model on each bar: half at the start, then 25% to 75% by the total score of all bars before this day."""
    d = np.where(np.isfinite(new) & np.isfinite(old), new - old, 0.0)
    total = np.r_[0.0, np.cumsum(d)]
    i = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    lead = np.clip(total[i] / _LEAD_BITS, -50.0, 50.0)
    return np.repeat(np.clip(1.0 / (1.0 + 2.0 ** -lead), _SHARE_LOW, 1.0 - _SHARE_LOW), np.diff(np.r_[i, len(day)]))


def mix(new, old, w: np.ndarray, how: str) -> np.ndarray:
    """Average of two forecasts with share ``w`` for the new one; where only one exists, that one."""
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        if how == "geometric":
            out = np.exp(w * np.log(new) + (1.0 - w) * np.log(old))
        elif how == "harmonic":
            out = 1.0 / (w / new + (1.0 - w) / old)
        else:
            out = w * new + (1.0 - w) * old
    return np.where(np.isfinite(new) & np.isfinite(old), out, np.where(np.isfinite(new), new, old))

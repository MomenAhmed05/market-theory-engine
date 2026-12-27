"""95% range of the mean trade when trades are not independent.

Trades that are open at the same time share the same price moves, and so do trades on neighbouring days. A range that draws
single trades (or single days) again is then too narrow. Here whole blocks of days are drawn again: one day when every trade
closes within a day, else two holding times and at least five days. With few blocks the range is widened by the Student-t factor.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

METHODS = ("bootstrap", "independent", "t")
MIN_BLOCK_DAYS = 5


def check_method(interval: str) -> None:
    if interval not in METHODS:
        raise ValueError("interval must be 'bootstrap', 'independent' or 't'")


def block_days(n_days: int, hold_days: int) -> int:
    """One day for trades that close within a day, else two holding times and at least five days. Never fewer than five blocks."""
    if hold_days <= 1:
        return 1
    return int(min(max(MIN_BLOCK_DAYS, 2 * int(hold_days)), max(1, int(n_days) // 5)))


def block_range(x, day, hold_days: int = 1, n_boot: int = 10_000, seed: int = 20261220) -> tuple[float | None, float | None, int]:
    """(low, high, days per block) for the mean of ``x``. ``day`` is the number of the trading day on which each trade starts.

    The window runs from the first start to the last exit. With trades in fewer than two blocks there is no range: (None, None, L).
    """
    x, day = np.asarray(x, dtype=float), np.asarray(day, dtype=np.int64)
    if not x.size:
        return None, None, 0
    day = day - day.min()
    nd = int(day.max()) + max(1, int(hold_days))
    L = block_days(nd, hold_days)
    u = np.unique(day // L).size
    if u < 2:
        return None, None, L
    mean = float(x.mean())
    s, n = np.bincount(day, x - mean, nd), np.bincount(day, minlength=nd)
    cs, cn = (np.concatenate([[0], np.cumsum(np.concatenate([v, v[:L]]))]) for v in (s, n))
    bs, bn = cs[L:L + nd] - cs[:nd], cn[L:L + nd] - cn[:nd]                      # sum and number of trades of the block from each day
    k = max(1, round(nd / L))
    rng = np.random.default_rng(int(seed))
    out = []
    for a in range(0, int(n_boot), 1000):
        ix = rng.integers(0, nd, (min(1000, int(n_boot) - a), k))
        c = bn[ix].sum(1)
        out.append(bs[ix].sum(1)[c > 0] / c[c > 0])
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    f = np.sqrt(u / (u - 1)) * stats.t.ppf(0.975, u - 1) / stats.norm.ppf(0.975)
    return float(mean + f * lo), float(mean + f * hi), L

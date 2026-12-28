"""95% range of the mean trade when trades are not independent.

Trades that are open at the same time share the same price moves, so a range that draws single trades again is too narrow. Here
the profit of every trade is split over the trading days on which it is open, and random blocks of days are drawn again
(stationary bootstrap, Politis and Romano 1994). The mean block grows slowly with the number of days, n^(1/3) / 2, because
neighbouring days can be linked. The holding time needs no rule of its own: a long trade simply counts on many days.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

METHODS = ("bootstrap", "independent", "t")


def check_method(interval: str) -> None:
    if interval not in METHODS:
        raise ValueError("interval must be 'bootstrap', 'independent' or 't'")


def block_days(n_days: int) -> float:
    """Mean length of a random block: about 1 day for 10 days, 2 for 60, 3 for 250, 5 for 1,000."""
    return max(1.0, float(n_days) ** (1 / 3) / 2)


def daily_range(profit, trades, n_boot: int = 10_000, seed: int = 20261220) -> tuple[np.ndarray, np.ndarray, float] | tuple[None, None, float]:
    """(low, high, mean block length) for the mean profit per trade.

    ``trades``: how much of a trade each trading day holds, from the first day to the last (the sum is the number of trades).
    ``profit``: profit of the open trades on each of these days, one row or several rows that share the same draws.
    With trades on fewer than two days there is no range: (None, None, length)."""
    p, w = np.atleast_2d(np.asarray(profit, dtype=float)), np.asarray(trades, dtype=float)
    n, days = w.size, int((w > 0).sum())
    L = block_days(n)
    u = min(days, n / L)                                                  # number of independent blocks
    if days < 2 or u <= 1.01:
        return None, None, L
    mean = p.sum(1) / w.sum()
    e = p - mean[:, None] * w
    rng, c, out = np.random.default_rng(int(seed)), np.arange(n), []
    size = int(np.clip(2_000_000 // n, 50, 1000))
    for a in range(0, int(n_boot), size):
        B = min(size, int(n_boot) - a)
        new = rng.random((B, n)) < 1 / L                                  # a new block starts here
        new[:, 0] = True
        start = rng.integers(0, n, (B, n))
        last = np.maximum.accumulate(np.where(new, c, 0), axis=1)
        ix = (np.take_along_axis(start, last, 1) + c - last) % n
        k = w[ix].sum(1)
        ok = k > 1e-9
        out.append(np.stack([row[ix].sum(1)[ok] / k[ok] for row in e]))
    lo, hi = np.percentile(np.concatenate(out, axis=1), [2.5, 97.5], axis=1)
    f = np.sqrt(u / (u - 1)) * stats.t.ppf(0.975, u - 1) / stats.norm.ppf(0.975)
    return mean + f * lo, mean + f * hi, L


def trade_range(day, trade, profit, share, cost, n_boot: int = 10_000, seed: int = 20261220, live=None) -> dict:
    """Ranges after and before costs from the parts of the trades.

    One entry per part: ``day`` it falls on, number of its ``trade``, ``profit`` before costs and ``share`` of the trade (the shares
    of a trade sum to 1). ``cost``: one number, or one per trade; a trade pays it in proportion to the shares. ``live``: days with
    prices; other days without a trade are left out. One trade alone gives no range."""
    day, trade, share = np.asarray(day, dtype=np.int64), np.asarray(trade, dtype=np.int64), np.asarray(share, dtype=float)
    if np.unique(trade).size < 2:                                        # one long trade has many days, but it is still one trade
        return {"net": [None, None], "gross": [None, None], "block_days": 1.0}
    first = int(day.min())
    w, g = np.bincount(day - first, share), np.bincount(day - first, profit)
    one = np.ndim(cost) == 0
    paid = float(cost) * w if one else np.bincount(day - first, np.asarray(cost, dtype=float)[trade] * share)
    if live is not None:
        keep = np.asarray(live, dtype=bool)[first:first + w.size] | (w > 0)
        w, g, paid = w[keep], g[keep], paid[keep]
    lo, hi, L = daily_range(g if one else np.stack([g, g - paid]), w, n_boot, seed)
    if lo is None:
        return {"net": [None, None], "gross": [None, None], "block_days": round(L, 2)}
    net = [float(lo[0]) - float(cost), float(hi[0]) - float(cost)] if one else [float(lo[1]), float(hi[1])]
    return {"net": net, "gross": [float(lo[0]), float(hi[0])], "block_days": round(L, 2)}


def split_days(start, end, market, sign, path, live_bars, bars_per_day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(day, trade, profit, share) of trades that hold the bars ``start`` to ``end`` - 1 of a cumulative return ``path`` (bars x markets).

    ``live_bars``: cumulative count of bars with a price. Bars without prices, for example a weekend, carry no share."""
    start, end, b = np.asarray(start, dtype=np.int64), np.asarray(end, dtype=np.int64), int(bars_per_day)
    d0, k = start // b, np.arange(start.size)
    out = []
    for j in range(int(((end - 1) // b - d0).max()) + 1 if start.size else 0):
        a, z = np.maximum(start, (d0 + j) * b), np.minimum(end, (d0 + j + 1) * b)
        on = z > a
        n, whole = (live_bars[z] - live_bars[a])[on], (live_bars[end] - live_bars[start])[on]
        s = np.where(whole > 0, n / np.maximum(whole, 1), 1.0 if j == 0 else 0.0)
        out.append(((d0 + j)[on], k[on], (sign * (path[z, market] - path[a, market]))[on], s))
    return tuple(np.concatenate(v) for v in zip(*out))

"""Entry points of the exact search behind ``scan``, ``date`` and ``tradeable``."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .. import blocks
from ..parallel import one_blas_thread

from ..baseline import ladder as _ladder
from ..config import EngineConfig
from ..stream import MarketStream
from . import exact


def one_table(data) -> None:
    """The search looks at one market at a time."""
    if isinstance(data, (dict, list, tuple)):
        raise ValueError(f"needs one table, not {len(data)}; run it once for each market")


def _steady_risk(g: dict, share: float = 1.0 / 3.0, window: int = 60) -> dict:
    """Daily bars: the forecast risk of a market is at least a third of its own median of the last 60 days.

    The two-part model can cancel itself for one day (1 day in 1,000 on futures). The move in bp (risk times z)
    does not change."""
    sig = np.asarray(g["sig"], dtype=np.float64)
    s = pd.Series(sig.ravel())
    least = share * s.where(s > 0).rolling(window, min_periods=20).median().shift(1).to_numpy().reshape(sig.shape)
    low = (sig > 0) & (sig < least)
    if not low.any():
        return g
    z = np.where(low, g["z"] * (sig / np.where(low, least, 1.0)), g["z"])
    return {**g, "sig": np.where(low, least, sig), "z": z}


def level_panel(s: MarketStream, cfg: EngineConfig, level_only: bool = False) -> exact.Panel:
    """One market with a fixed past-only baseline. ``level_only``: only the level and the volatility are taken off."""
    grids = {}
    for fac, spec in zip(("r", "f"), cfg.exact_bstar):
        if fac == "f" and not s.has_flow:
            grids["f"] = {k: np.full(s.ts.size, np.nan) for k in ("z", "nu", "mu", "sig")}
            continue
        if fac == "r" and (level_only or s.bar_steps >= 288):
            base, zone = spec.split("@")
            spec = base + "0@" + ("UTC" if s.bar_steps >= 288 else zone)
        elif s.bar_steps >= 288:
            spec = "B0@UTC"
        with one_blas_thread():          # the same rounding for every number of threads
            m, F = _ladder.fit_member(s, fac, spec, cfg, H=(), causal_return=True)
        grids[fac] = {k: _ladder.to_grid(m, F, k) for k in ("z", "nu", "mu", "sig")}
        if fac == "r" and s.bar_steps >= 288:
            grids[fac] = _steady_risk(grids[fac])
    return exact.build_panel({"market": s}, {"market": grids})


def date_items(P: exact.Panel, items: list[dict], cfg: EngineConfig, alpha: float, n_perm: int) -> list[dict | None]:
    """Start and stop dates of exact rules, from their evidence per day."""
    from .dating import cusum_date

    days = P.day_ts()
    warm = min(20 if P.bpd >= 24 else 100, P.nd // 4)
    out = []
    for j, it in enumerate(items):
        D = exact.day_evidence(P, cfg, it)[warm:]
        on = np.flatnonzero(D != 0)
        r = cusum_date(D[on], rng_seed=7 + j, n_perm=n_perm) if on.size > 30 else None
        if r is None:
            out.append(None)
            continue
        at = lambda k: int(on[min(max(0, k), on.size - 1)]) + warm
        out.append({
            "declared": bool(r["p"] <= alpha), "date": str(days[at(r["k"])].date()), "day_index": at(r["k"]),
            "direction": r["direction"], "p": r["p"], "T": r["T"], "mean_before": r["mean_before"],
            "mean_after": r["mean_after"], "n_days": int(on.size), "first_day_index": at(0),
            "ci90_days": [at(r["ci90_idx"][0]), at(r["ci90_idx"][1])], "r1": r["r1"], "block_len": r["block_len"],
            "burst_days": None,
        })
    return out


def _day_boot(x: np.ndarray, d: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """95% interval of the mean trade, resampling whole days (trades of one day are not independent)."""
    _, ix = np.unique(d, return_inverse=True)
    g, n = np.bincount(ix, x), np.bincount(ix)
    rng = np.random.default_rng(seed)
    b = []
    for a in range(0, n_boot, 1000):
        k = rng.integers(0, g.size, (min(1000, n_boot - a), g.size))
        b.append(g[k].sum(1) / n[k].sum(1))
    lo, hi = np.percentile(np.concatenate(b), [2.5, 97.5])
    return float(lo), float(hi)


def _day_t(x: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """95% Student-t interval of the mean trade, clustered by whole day."""
    from scipy import stats as _scipy_stats

    _, ix = np.unique(d, return_inverse=True)
    g, n = np.bincount(ix, x), np.bincount(ix)
    D = int(g.size)
    mu = float(g.sum() / max(float(n.sum()), 1.0))
    if D < 2:
        return mu, mu
    res = g - mu * n
    se = float(np.sqrt(np.sum(res * res) / (D * (D - 1))) / (n.sum() / D))
    q = float(_scipy_stats.t.ppf(0.975, D - 1))
    return float(mu - q * se), float(mu + q * se)


def trade_items(P: exact.Panel, items: list[dict], cfg: EngineConfig, cost_bp: float, d0: int, n_boot: int = 10_000,
                seed: int = 20261220, *, cost_vec: np.ndarray | None = None,
                gap_bp: np.ndarray | None = None, force_offset: int | None = None, interval: str = "bootstrap") -> list[dict]:
    """Profit per trade after cost, from day ``d0`` on.

    A rule is TRADEABLE only if the whole interval is above zero AND it still earns with a one-bar later entry.
    """
    sc = exact.ExactScanner(P, cfg)
    C = exact._cum(exact.outright_returns(P))
    has_price = np.isfinite(P.r).any(1)
    live, live_day = np.r_[0, np.cumsum(has_price)], has_price[:P.nd * P.bpd].reshape(P.nd, P.bpd).any(1)
    out = []
    for j, it in enumerate(items):
        c = exact.rule_from_item(it)
        if c.target != "PRICE":
            out.append({"computable": False, "reason": f"targets {c.target.lower()}, not return", "verdict": None})
            continue
        t, i, e = sc.events_of(c)
        w = int(c.prog["w_post"])
        lag = int(c.prog.get("entry_lag", 0)) + (int(force_offset) if force_offset is not None else 0)
        k = (t >= d0 * P.bpd) & (t + lag + 1 + w <= P.nd * P.bpd)
        if gap_bp is not None:
            k &= np.isfinite(gap_bp[np.minimum(t + lag, gap_bp.size - 1)])
        if cost_vec is not None:
            k &= np.isfinite(cost_vec[np.minimum(t + lag, cost_vec.size - 1)]) & np.isfinite(
                cost_vec[np.minimum(t + lag + w - 1, cost_vec.size - 1)]
            )
        t, i = t[k], i[k]
        sg = c.sign * (e[k] if e is not None else np.ones(t.size))
        rec = {"computable": True, "reason": None, "n_firings": int(t.size), "entry_lag": lag}
        if gap_bp is not None:
            rec["fill"] = "open"
        if force_offset is not None:
            rec["forced_offset"] = int(force_offset)
        if cost_vec is not None:
            rec["cost_bp_kind"] = "per_bar"
        if interval != "bootstrap":
            rec["interval_method"] = interval
        if not t.size:
            out.append({**rec, "gross_bp": None, "net_bp": None, "interval_bp": [None, None],
                        "gross_interval_bp": [None, None], "break_even_bp": None, "verdict": "UNDETERMINED"})
            continue
        day = t // P.bpd
        if cost_vec is not None:
            cost = 0.5 * (cost_vec[t + lag] + cost_vec[t + lag + w - 1])
        else:
            cost = float(cost_bp)
        gap0 = gap_bp[t + lag] if gap_bp is not None else 0.0
        g = sg * (C[t + lag + w, i] - C[t + lag, i] - gap0)
        if gap_bp is not None:
            gap1 = gap_bp[t + lag + 1]
            ok1 = np.isfinite(gap1)
            late = sg[ok1] * (C[t[ok1] + lag + 1 + w, i[ok1]] - C[t[ok1] + lag + 1, i[ok1]] - gap1[ok1])
            cost1 = cost[ok1] if isinstance(cost, np.ndarray) else cost
            nl = float((late - cost1).mean()) if late.size else 0.0
        else:
            late = sg * (C[t + lag + 1 + w, i] - C[t + lag + 1, i])
            nl = float((late - cost).mean())
        L = {}
        if interval == "bootstrap":
            d_, k_, p_, s_ = blocks.split_days(t + lag, t + lag + w, i, sg, C, live, P.bpd)
            if gap_bp is not None:                                                          # entry at the open: the gap is not earned
                p_[:t.size] -= sg * gap0                                                    # the first day of each trade comes first
            q = blocks.trade_range(d_, k_, p_, s_, cost, n_boot, seed + j, live_day)
            (lo, hi), (glo, ghi), L["block_days"] = q["net"], q["gross"], q["block_days"]
        elif np.unique(day).size < 2:
            lo = hi = glo = ghi = None
        elif interval == "t":
            lo, hi = _day_t(g - cost, day)
            glo, ghi = _day_t(g, day)
        else:
            lo, hi = _day_boot(g - cost, day, n_boot, seed + j)
            glo, ghi = _day_boot(g, day, n_boot, seed + j)
        v = "UNDETERMINED" if lo is None else "TRADEABLE" if lo > 0 and nl > 0 else ("NOT TRADEABLE" if hi < 0 else "UNDETERMINED")
        extra_cost = {"cost_bp_min": float(np.min(cost)), "cost_bp_max": float(np.max(cost))} if cost_vec is not None else {}
        out.append({**rec, "gross_bp": float(g.mean()), "net_bp": float((g - cost).mean()), "interval_bp": [lo, hi],
                    "gross_interval_bp": [glo, ghi], "break_even_bp": float(g.mean()), "net_bp_one_bar_later": nl,
                    "cost_bp_mean": float(np.mean(cost)), **extra_cost,
                    **({"big_move_trades": big} if (big := exact.big_move_trades(P, i, t + lag, w)) else {}), "n_days": int(np.unique(day).size), **L, "verdict": v})
    return out

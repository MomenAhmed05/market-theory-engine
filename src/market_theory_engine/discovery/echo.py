"""Which confirmed rules are only echoes of a stronger one?

One strong pattern makes other rules true as well. A burst every 4 hours lifts the average, so the quiet hours between two bursts
look like a fall of their own, often at a half or a third of the period. A clock time that meets the cycle often looks like a clock
rule. All of them are real statements about the data, but they are one edge and not five.

Strongest rule first, the effect of the rules that stand on their own is taken out of the returns, and each later rule is asked
again on the unseen last third. A rule that loses its strength is an echo. Nothing is deleted: an echo names its main rule.
The effect of a rule has three parts: its own bars, one weight for each place; the level that it moves on all other bars; and for
a cycle also the rest of the cycle, because the forecast needs some bars to forget a burst. Weights come from earlier months only.

One more kind of echo comes from the forecast itself. It knows only momentum that is the same up and down. When the price goes on
after highs only, the forecast also expects it to go on after lows, is wrong there, and "the price rises after lows" looks like a
rule. Such a rule is not in the returns: who trades it loses. So a price rule must also hold in the returns themselves. If it does
not, it is set aside as ``forecast_only``, also when it is the only rule.
"""

from __future__ import annotations

import numpy as np

from ..config import EngineConfig
from ..parallel import one_blas_thread
from ..stream import MarketStream
from . import exact, families, fitting
from .program import episode_bars

KEEP = exact.ECHO        # a rule that stands on its own keeps at least this share of its strength
CLEAR = 2.0              # below this many standard errors nothing clear is left ...
LOST = 0.75              # ... if the main rule also took at least a quarter of it
PLACES = 12              # places inside a rule, and parts of the rest of a cycle
BESIDE = 12              # bars before and after a cycle rule that get one place each: the search knows bursts up to 6 bars only


class _Rule:
    def __init__(self, start, sign, width, target, period=0, after_move=False):
        self.start, self.sign, self.width, self.target, self.period = start, sign, int(width), target, int(period)
        self.after_move = bool(after_move)                                     # it depends on earlier moves, not on the clock alone

    def bars(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """All bars of the rule with their direction; two trades on one bar add up."""
        v = np.zeros(n)
        for q in range(self.width):
            k = self.start + q
            ok = k < n
            np.add.at(v, k[ok], self.sign[ok])
        on = np.flatnonzero(v)
        return on, v[on]

    def effect(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Columns of what this rule does: the places from one bar before to one bar after it, and the rest of a cycle."""
        out = []
        for part in np.array_split(np.arange(-1, self.width + 1), min(PLACES, self.width + 2)):
            k = (self.start[:, None] + part[None, :]).ravel()
            v = np.repeat(self.sign, part.size)
            ok = (k >= 0) & (k < n)
            out.append((k[ok], v[ok]))
        rest = self.period - self.width - 2
        if rest >= 1 and self.start.size:                                      # everything with the same period is the same cycle
            phase = (np.arange(n) - int(self.start[0]) - self.width - 1) % self.period
            near = min(BESIDE, rest // 2)
            parts = [np.arange(q, q + 1) for q in range(near)]
            parts += [rest - 1 - x[::-1] for x in parts]
            parts += [x for x in np.array_split(np.arange(near, rest - near), PLACES) if x.size]
            for part in parts:
                k = np.flatnonzero((phase >= part[0]) & (phase <= part[-1]))
                out.append((k, np.ones(k.size)))
        return out


def _target(kernel: str) -> tuple[str, float]:
    return ("FLOW" if kernel.startswith("FLOW") else "VOL" if kernel.startswith("VOL") else "PRICE"), -1.0 if kernel.endswith("-") else 1.0


def _runs(b: np.ndarray, v: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """First bars of the trades behind a list of bars."""
    if not b.size:
        return b, v
    new = np.r_[True, (np.diff(b) > 1) | (np.diff(v) != 0)]
    first = b[new]
    place = b - first[np.cumsum(new) - 1]
    on = place % max(1, width) == 0
    return b[on], v[on]


def _read(s: MarketStream, cfg: EngineConfig, grids: dict, P, scanner, item: dict) -> _Rule | None:
    """The rule on the bars of the panel, or None for a kind that cannot be asked again (learned rules, user kinds)."""
    fam, p = item["family"], item.get("program") or item
    if fam.startswith("EXACT-"):
        c = exact.rule_from_item(item)
        t, _, e = scanner.events_of(c)
        o = np.argsort(t, kind="stable")
        plain = str(p.get("drive", "none")) == "none"
        return _Rule(t[o] + scanner.lag, c.sign * (np.ones(t.size) if e is None else np.sign(e[o])), p["w_post"], c.target,
                     p.get("period_bars", 0) if plain else 0, fam in ("EXACT-STATE", "EXACT-SIGNED") or not plain or bool(p.get("trend_bars")))
    ker = str(item["actor"][1] if item.get("actor") else p.get("kernel", ""))
    width, period = int(p.get("w_post") or p.get("w") or (item["actor"][2] if item.get("actor") else 1)), 0
    if fam == "STATE-X":
        b, d = families.statex_program_episodes(s, grids, p, cfg)
        v = np.ones(b.size) if d is None else np.asarray(d, dtype=float)
        if d is not None:                                                     # the direction of each trade already holds the sign
            ker = "PRICE+"
    elif fam == "CLOCK-RET":
        zone = s.with_zone(str(p.get("zone", "UTC")))
        b, v = families._cr_program_cols(p, {int(p["T"]): families._cr_trailing_sign(s.r, int(p["T"]))}, zone.tod, s.ts.size)
        ker = (ker or "PRICE") + ("-" if (item.get("sign") or 1) < 0 else "+")
    elif fam in ("CLOCK-LOC", "CLOCK-FLOC", "PERIODIC", "DATED") and not ker.startswith("REVERSAL"):
        b = episode_bars(s, item, cond_set=cfg.cond_set)
        v = np.ones(b.size)
        period = int(p.get("period_bars", 0)) if s.bar_steps == 1 else 0
    else:
        return None
    target, sign = _target("FLOW" + ker[-1:] if fam == "CLOCK-FLOC" else ker)
    k = np.searchsorted(P.ts_sec, s.ts_sec[b])
    ok = k < P.ts_sec.size
    o = np.argsort(k[ok], kind="stable")
    start, d = _runs(k[ok][o], v[ok][o] * sign, width)
    return _Rule(start, d, width, target, period, fam in ("STATE-X", "CLOCK-RET"))


def _strength(z, nu, rule: _Rule, unseen, day) -> float:
    """Sum over the days divided by its error, on the unseen part."""
    b, v = rule.bars(z.size)
    m = unseen[b]
    b, v = b[m], v[m]
    if not b.size:
        return 0.0
    g = exact._score(z[b][:, None], nu[b][:, None], rule.target)[:, 0]
    d = np.bincount(day[b], g * v)
    d = d[d != 0]
    return float(d.sum() / np.sqrt((d * d).sum())) if d.size > 5 else 0.0


def _without(z, nu, month, mains: list[_Rule], target: str) -> np.ndarray:
    """What is left after the effect of the main rules, each weight learned on earlier months."""
    n = z.size
    cols = [c for m in mains for c in m.effect(n)]
    cols.append((np.arange(n), np.ones(n)))                                   # the level
    vol = target == "VOL"
    fit = fitting.fit(z, nu, month, loc_cols=[] if vol else cols, scale_cols=cols if vol else [])
    return fitting.adjusted_z(z, fit)


def mark(s: MarketStream, cfg: EngineConfig, grids: dict, P, items: list[dict], unseen_from: int) -> list[dict | None]:
    """For each confirmed rule: {"main": place of its main rule or None, "alone": strength, "left": strength after the main rules,
    "in_returns": strength in the returns without a forecast (price rules), "forecast_only": True when it is not there}.

    ``unseen_from``: first second of the unseen part. None for a kind of rule that cannot be asked again."""
    if not items:
        return []
    with one_blas_thread():
        scanner = exact.ExactScanner(P, cfg)
        rules = [_read(s, cfg, grids, P, scanner, x) for x in items]
        n = P.Z.shape[0]
        t = P.ts_sec[:n]
        day, unseen = ((t - t[0]) // 86_400).astype(np.int64), t >= unseen_from
        m = t.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64)
        month = m - m[0]
        side = {k: (np.asarray(Z[:, 0], dtype=np.float64), np.where(np.isfinite(N[:, 0]), N[:, 0], 5.0).astype(np.float64))
                for k, Z, N in (("PRICE", P.Z, P.NU), ("VOL", P.Z, P.NU), ("FLOW", P.F, P.NUF)) if Z is not None}
        rules = [r if r is not None and r.target in side and r.start.size else None for r in rules]
        for r in rules:
            if r is not None and r.target == "VOL":                            # a volatility rule may name no direction
                z, nu = side["VOL"]
                r.sign = r.sign * (1.0 if _strength(z, nu, r, ~unseen, day) >= 0 else -1.0)
        for i, r in enumerate(rules):                                          # a flow rule of the default search may live on price
            if r is not None and r.target == "FLOW" and items[i]["family"] in ("PERIODIC", "STATE-X"):
                way = 1.0 if _strength(*side["PRICE"], r, ~unseen, day) >= 0 else -1.0
                q = _Rule(r.start, r.sign * way, r.width, "PRICE", r.period, r.after_move)
                if _strength(*side["PRICE"], q, unseen, day) > _strength(*side["FLOW"], r, unseen, day):
                    rules[i] = q
        alone = [None if r is None else _strength(*side[r.target], r, unseen, day) for r in rules]
        with np.errstate(divide="ignore", invalid="ignore"):
            plain = np.asarray(P.r[:, 0], dtype=np.float64) / np.asarray(P.sig[:, 0], dtype=np.float64)      # returns without a forecast
        plain[~np.isfinite(side["PRICE"][0])] = np.nan

        def ask(r, by) -> float:
            """Strength of a rule after the rules ``by``. Beside a rule on earlier moves: the lower one of forecast error and return."""
            z, nu = side[r.target]
            left = _strength(_without(z, nu, month, by, r.target), nu, r, unseen, day)
            if r.target == "PRICE" and any(k.after_move and k.target == "PRICE" for k in by):
                left = min(left, _strength(_without(plain, nu, month, by, r.target), nu, r, unseen, day))
            return left

        # a rule that is only in the forecast error can look stronger than its cause, so the lower strength sets the order
        real = [None if a is None or rules[i].target != "PRICE" else _strength(plain, side["PRICE"][1], rules[i], unseen, day) for i, a in enumerate(alone)]
        rank = [a if q is None else min(a, q) for a, q in zip(alone, real)]
        out: list[dict | None] = [None] * len(items)
        mains: list[int] = []
        for i in sorted((i for i, a in enumerate(alone) if a is not None), key=lambda i: -rank[i]):
            r, a = rules[i], alone[i]
            left = a if not mains else ask(r, [rules[k] for k in mains])
            echo = bool(mains) and a > 0 and (left < KEEP * a or (left < CLEAR and left < LOST * a))
            main = None
            if echo:                                                           # the main rule that explains most of it
                rest = [left] if len(mains) == 1 else [ask(r, [rules[k]]) for k in mains]
                main = mains[int(np.argmin(rest))]
            only = main is None and real[i] is not None and a > 0 and real[i] < CLEAR and real[i] < KEEP * a
            if main is None and not only and items[i].get("holds_after_counting", True):       # a rule that is not confirmed explains nothing
                mains.append(i)
            out[i] = {"main": main, "alone": round(a, 2), "left": round(left, 2)}
            if real[i] is not None:
                out[i].update(in_returns=round(real[i], 2), forecast_only=only)
    return out

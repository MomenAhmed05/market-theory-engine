"""Repeated checks: the same data, checked again each month, is a new chance to be lucky each time.

A rule without any profit after costs gets TRADEABLE in one check with a chance of about 2.5%. Checked each month it gets it at least
once in 10% to 14% of cases when the test keeps its first day and grows, and in 24% to 61% when the test is always the newest N days
(20,000 made-up rules in each of eight cases, 1 to 10 years).

- a small list on this computer remembers which data sets were checked. It keeps numbers made from the daily returns, never a price,
  a name or a result, and it is never sent anywhere. ``MTE_CHECKS=off`` switches it off, ``MTE_CHECKS=<file>`` moves it.
- on request (``plan_years``) a stricter limit for a planned number of years: ``2.23 x sqrt(planned years / years so far)``. With a
  fixed first day the 10% to 14% become 1.9% to 2.4%, but a good rule needs longer to pass.
- a rule on an own column must be rarer when many different columns were tried on the same prices."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time

import numpy as np

KEEP = 256                  # numbers that stand for one data set
KEEP_COLUMN = 64            # numbers that stand for one own column
SAME = 0.5                  # this share of them must agree in the time that both sets cover
SEARCH = "search"           # the mark of a search with own columns; the other lines are checks with a cost
FEW = 8                     # fewer common numbers decide nothing
EDGE = 2.2284               # height of the limit at the end of the plan: 2.5% wrong TRADEABLE over all monthly checks together
ONCE = 1.96                 # limit of a single check
YEAR = 365.25


def _file() -> pathlib.Path | None:
    v = os.environ.get("MTE_CHECKS", "")
    if v.strip().lower() in ("off", "0", "no", "false"):
        return None
    return pathlib.Path(v) if v.strip() else pathlib.Path.home() / ".cache" / "mte" / "checks.jsonl"


def _mix(x: np.ndarray) -> np.ndarray:
    """A fixed shuffle of 64-bit numbers."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _smallest(H: list, T: list, keep: int, a: int, b: int) -> dict:
    h, t = np.concatenate(H), np.concatenate(T)
    k = np.argsort(h)[:keep]
    return {"h": [f"{int(x):016x}" for x in h[k]], "d": [int(x) for x in t[k]], "a": a, "b": b}


def _name(x) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.blake2b(str(x).encode(), digest_size=8).digest(), "little"))


def marks(series: dict) -> dict | None:
    """What stands for a data set: the ``KEEP`` smallest numbers made from market, day and rounded return of the day.
    ``series``: {name: (seconds, closes)}. Prices times a factor, another order or more days give the same numbers."""
    H, T, a, b = [], [], None, None
    for name, (sec, close) in series.items():
        c = np.asarray(close, dtype=np.float64)
        ok = np.isfinite(c) & (c > 0)
        day, c = (np.asarray(sec)[ok] // 86_400).astype(np.int64), c[ok]
        if len(c) < 2:
            continue
        end = np.flatnonzero(np.r_[day[1:] != day[:-1], True])         # the last price of each day
        day, c = day[end], c[end]
        r = np.rint(np.diff(np.log(c)) * 1e4).astype(np.int64)
        h = _mix(_mix(_name(name) ^ day[1:].astype(np.uint64)) ^ r.astype(np.uint64))
        k = np.argsort(h)[:KEEP]
        H.append(h[k])
        T.append(day[1:][k])
        if len(day) > 1:
            a, b = min(int(day[1]), a if a is not None else int(day[1])), max(int(day[-1]), b if b is not None else int(day[-1]))
    if not H or a is None:
        return None
    return _smallest(H, T, KEEP, a, b)


def column_marks(columns: dict) -> list[dict]:
    """The same for each own column: market, day and the last value of the day, rounded to 4 digits. The name of the column does
    not count, a renamed column is the same one. ``columns``: {column: {market: (seconds, values)}}."""
    out = []
    for each in columns.values():
        H, T = [], []
        for name, (sec, value) in each.items():
            v = np.asarray(value, dtype=np.float64)
            ok = np.isfinite(v)
            day, v = (np.asarray(sec)[ok] // 86_400).astype(np.int64), v[ok]
            if len(v) == 0:
                continue
            end = np.flatnonzero(np.r_[day[1:] != day[:-1], True])
            day, v = day[end], v[end]
            u, n = np.unique(v, return_counts=True)
            if n.max() > len(v) / 2:                                   # mostly one value, as in a news flag: only the other days say what it is
                day, v = day[v != u[n.argmax()]], v[v != u[n.argmax()]]
            size = np.floor(np.log10(np.abs(np.where(v == 0, 1.0, v))))
            w = np.rint(v / 10.0 ** (size - 3)) * 16 + np.clip(size, -7, 8)               # 4 digits, and the place of the point
            h = _mix(_mix(_name(name) ^ day.astype(np.uint64)) ^ w.astype(np.int64).astype(np.uint64))
            k = np.argsort(h)[:KEEP_COLUMN]
            H.append(h[k])
            T.append(day[k])
        if sum(map(len, H)):
            out.append(_smallest(H, T, KEEP_COLUMN, int(min(t.min() for t in T if len(t))), int(max(t.max() for t in T if len(t)))))
    return out


def _ids(new: list[dict], old: list[dict]) -> tuple[list[str], dict]:
    """The id of each column (that of an equal earlier column, if there is one), and the marks of those never seen before."""
    known = {i: m for x in old for i, m in (x.get("new") or {}).items() if {"h", "d", "a", "b"} <= set(m)}
    ids, first = [], {}
    for m in new:
        i = next((i for i, q in {**known, **first}.items() if overlap(q, m) >= SAME), None)
        if i is None:
            i = m["h"][0]
            first[i] = m
        ids.append(i)
    return sorted(set(ids)), first


def overlap(p: dict, q: dict) -> float:
    """Share of common numbers in the days that both data sets cover."""
    a, b = max(p["a"], q["a"]), min(p["b"], q["b"])
    if a > b or not p["h"] or not q["h"]:
        return 0.0
    top = min(p["h"][-1], q["h"][-1])
    x, y = ({h for h, d in zip(m["h"], m["d"]) if a <= d <= b and h <= top} for m in (p, q))
    n = min(len(x), len(y))
    return len(x & y) / n if n >= FEW else 0.0


def _read(f: pathlib.Path) -> list[dict]:
    out = []
    try:
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                x = json.loads(line)
                if isinstance(x, dict) and {"h", "d", "a", "b", "end", "set"} <= x.keys():
                    out.append(x)
            except ValueError:                             # half a line from a stopped run
                continue
    except (OSError, UnicodeDecodeError):
        pass
    return out


def count(series: dict, settings: dict, start=None, plan_years: float | None = None) -> dict | None:
    """Writes this check into the list and says how often this data set was checked. None: the list is off or cannot be used.
    The same data up to the same day with the same settings gives the same answer, so it counts once. ``start``: first day of the test."""
    f = _file()
    m = marks(series) if f is not None else None
    if m is None:
        return None
    s = hashlib.blake2b(json.dumps(settings, sort_keys=True, default=str).encode(), digest_size=6).hexdigest()
    old = [x for x in _read(f) if x["set"] != SEARCH and overlap(x, m) >= SAME]
    row = {**m, "end": m["b"], "set": s, "at": time.strftime("%Y-%m-%d"), **({"from": str(start)[:10]} if start is not None else {}),
           **({"plan": float(plan_years)} if plan_years else {})}
    if not any(all(x.get(k) == row.get(k) for k in ("end", "set", "from")) for x in old):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as g:
                g.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError:
            return None
        old.append(row)
    return {"checks": len({(x["end"], x["set"], x.get("from")) for x in old}), "settings": len({x["set"] for x in old}), "first": min(x.get("at", "") for x in old),
            "starts": sorted({x["from"] for x in old if x.get("from")}), "plans": sorted({x["plan"] for x in old if x.get("plan")})}


def searched(series: dict, columns: dict) -> int | None:
    """Writes this search with own columns into the list. Returns how many different sets of own columns were searched on these prices
    so far, this one included. The same columns again, also with more days or other names, are no new search."""
    f = _file()
    m = marks(series) if f is not None and columns else None
    if m is None:
        return None
    near = [x for x in _read(f) if overlap(x, m) >= SAME]
    cols, first = _ids(column_marks(columns), near)
    if not cols:
        return None
    sets = {tuple(x.get("cols") or []) for x in near if x["set"] == SEARCH}
    if tuple(cols) not in sets:
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as g:
                g.write(json.dumps({**m, "cols": cols, **({"new": first} if first else {}), "end": m["b"], "set": SEARCH, "at": time.strftime("%Y-%m-%d")},
                                   separators=(",", ":")) + "\n")
        except OSError:
            return None
    return len(sets | {tuple(cols)})


def strict(net: float, low: float, high: float, years: float, plan_years: float) -> dict:
    """The limit for a rule that is checked again and again until ``plan_years`` of test days are there. ``low``, ``high``: 95% range of ``net``."""
    wide = (high - low) / (2 * 1.96)
    t = float(net / wide) if wide > 0 else 0.0
    need = float(max(EDGE * np.sqrt(plan_years / max(years, 1e-9)), ONCE))
    over = years > plan_years
    return {"plan_years": float(plan_years), "years": float(years), "t": t, "needed": need, "over": bool(over), "passes": bool(t > need and low > 0 and not over)}


def text(checks: dict | None, trade: list | None, holdout: dict | None) -> list[tuple[str, str]]:
    """Lines for the report."""
    out, c = [], checks
    if c and c["checks"] > 1:
        more = f", {c['settings']} different settings" if c["settings"] > 1 else ""
        out.append(("checked", f"{c['checks']} times since {c['first']}{more}: each check is a new chance to be lucky"))
        if holdout and len(c["starts"]) > 1:
            out.append(("", f"the test did not always start on the same day. Keep the first day {c['starts'][0]}: a larger --holdout-days each time"))
    s = next((t["strict"] for t in trade or [] if isinstance(t, dict) and t.get("strict")), None)
    if s and s["over"]:
        out.append(("plan", f"{s['years']:.1f} years are tested, the plan was {s['plan_years']:g}: the plan is over, only new data can start a new one"))
    elif s:
        best = max(t["strict"]["t"] for t in trade if isinstance(t, dict) and t.get("strict"))
        out.append(("plan", f"year {s['years']:.1f} of {s['plan_years']:g}: best score {best:.1f}, needed now {s['needed']:.1f}"))
    if c and len(c["plans"]) > 1:
        out.append(("", f"the plan was changed ({', '.join(f'{x:g}' for x in c['plans'])} years): then the limit does not hold what it promises"))
    return out

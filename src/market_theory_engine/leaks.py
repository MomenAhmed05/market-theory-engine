"""Leak guard: does a column know the future?

``check_causal(build, data)`` is the strong tool. It runs the function that makes the columns again on shortened and on changed
data. A value that changes when only later rows change knows the future. In a blind test with leaks written by somebody else it
found 270 of 270, and flagged none of 135 honest columns.

``hygiene(data)`` looks only at the finished table: exact traces of computations over the whole table, and the shape of the link
with later moves. It is quick and needs no function, but it finds only a part: 46 of the same 270 leaks.
No finding means "no leak found by these tests". It never means "no leak"."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

CARRY = "x_carry_bp"         # the cost of holding is known before and enters only the profit
K, FAR = 24, (100, 200)
LIM = {"R1_m": .20, "R1_m_n": 6., "R1_q": .35, "R1_q_n": 8., "R2": .08, "R2_n": 5., "R2_flat": .7, "R2_cliff": .3, "R3_corr": .9, "R3_size": .6, "R3": .08, "R3_n": 5., "R4_1": .30, "R4": .08, "R4_n": 5.,
       "R5": .5, "R5_events": 50, "R5_se": 6., "R6": .15, "R6_n": 5., "NOTE1": .30}


def moves(close: np.ndarray) -> np.ndarray:
    """Return of each bar in units of its past-only volatility, cut at plus and minus 8."""
    r = np.full(close.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    v = pd.DataFrame(r ** 2).ewm(span=60, min_periods=20, ignore_na=True).mean().shift(1).to_numpy() ** .5
    return np.clip(r / np.where(v > 0, v, np.nan), -8, 8)


def _std_ranks(a: np.ndarray) -> np.ndarray:
    q = pd.DataFrame(a).rank().to_numpy()
    q = q - np.nanmean(q, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return q / np.nanstd(q, 0)


def curve(x: np.ndarray, z: np.ndarray, hs) -> tuple[np.ndarray, np.ndarray]:
    """Rank link of x[t] with z[t + h] per market; returns (len(hs), markets) and the number of pairs."""
    a, b = _std_ranks(x), _std_ranks(z)
    A, B, fa, fb = np.nan_to_num(a), np.nan_to_num(b), np.isfinite(a).astype(np.float32), np.isfinite(b).astype(np.float32)
    n = len(x)
    M, N = np.full((len(hs), x.shape[1]), np.nan), np.zeros((len(hs), x.shape[1]))
    for j, h in enumerate(hs):
        if abs(h) >= n - 30:
            continue
        p, q = (slice(0, n - h), slice(h, n)) if h >= 0 else (slice(-h, n), slice(0, n + h))
        m = (fa[p] * fb[q]).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            M[j] = np.where(m >= 60, (A[p] * B[q]).sum(0) / m, np.nan)
        N[j] = m
    return M, N


def _steps(v: np.ndarray) -> float:
    u = np.unique(v[:200_000])
    return float(np.diff(u).min()) if u.size > 1 else 0.0


def fingerprints(name: str, X: np.ndarray, r: np.ndarray) -> list[dict]:
    out, S = [], X.shape[1]
    fin = np.isfinite(X)
    if fin.sum() < 60:
        return out
    add = lambda code, v, text, m=None: out.append(dict(column=name, level="EXACT", code=code, value=v, market=m, text=text))
    # per time step standardised or demeaned over markets: honest
    cs_mean = False
    if S >= 3:
        mu = _over_markets(np.nanmean, X)
        w = fin.sum(1) >= 3
        if w.any():
            cs_mean = bool(np.nanmax(np.abs(mu[w])) < 1e-6 * max(1e-12, np.nanstd(X)))
    hits: dict[str, int] = {}
    groups = [(i, X[fin[:, i], i]) for i in range(S)] + ([(-1, X[fin])] if S > 1 else [])
    for i, v in groups:
        n = v.size
        if n < 60 or np.all(v == v[0]):
            continue
        u, c = np.unique(v, return_counts=True)
        if u.size < 3:
            continue
        if not cs_mean and u.size >= 20:
            tol = max(1e-9, 3 * _steps(v) / np.sqrt(12 * n)) if _steps(v) > 1e-7 else 1e-9
            if tol < 1e-3 and abs(v.mean()) <= tol and min(abs(v.std() - 1), abs(v.std(ddof=1) - 1)) <= tol:
                hits["F1" if i >= 0 else "F2"] = hits.get("F1" if i >= 0 else "F2", 0) + 1
        if u.size >= 50 and v.max() == 1.0 and v.min() in (0.0, -1.0) and c[0] <= 2 and c[-1] <= 2 and not (S >= 3 and _reaches_ends(X)):
            hits["F3"] = hits.get("F3", 0) + 1
        if i >= 0 and u.size >= 60 and u.size == n and np.ptp(np.diff(u)) <= 1e-9 * (u[-1] - u[0]) and np.any(np.diff(v) < 0) and np.any(np.diff(v) > 0) and not _odd_line(v):
            hits["F4"] = hits.get("F4", 0) + 1
        if i >= 0 and 4 <= u.size <= 100 and n >= 200 and c.max() - c.min() <= 1 and np.count_nonzero(np.diff(v)) > 2 * u.size and not _periodic(X[:, i]):
            hits["F4"] = hits.get("F4", 0) + 1
        if i >= 0 and 8 <= u.size <= n // 20:
            row, col = fin[:, i], r[:, i]
            k = np.searchsorted(u, X[row, i])
            t = np.flatnonzero(row)
            for h in range(1, K + 1):
                q = t + h < len(col)
                g = np.where(q, col[np.minimum(t + h, len(col) - 1)], np.nan)
                ok = np.isfinite(g)
                m = np.bincount(k[ok], minlength=u.size)
                if (m < 5).any():
                    continue
                if np.corrcoef(u, np.bincount(k[ok], g[ok], minlength=u.size) / m)[0, 1] >= .995:
                    hits["F6"] = hits.get("F6", 0) + 1
                    break
    words = {"F1": "mean is exactly 0 and the spread exactly 1 over all rows: it was scaled with the whole table", "F2": "mean 0 and spread 1 over all rows: it was scaled with the whole table",
             "F3": "it reaches 0 and 1 exactly once: it was scaled with the lowest and highest value of the whole table", "F4": "evenly spaced ranks or equal groups over all rows: ranks of the whole table",
             "F6": "its values are the mean later move of their own group: the target is inside the column"}
    for k_, m in hits.items():
        add(k_, m, words[k_])
    return out


def _reaches_ends(X: np.ndarray) -> bool:
    """Ranks or min-max over markets reach 0 and 1 in most time steps."""
    with np.errstate(invalid="ignore"):
        return bool(np.mean(np.nanmax(X, 1) == 1.0) > .2)


def _odd_line(v: np.ndarray) -> bool:
    """A steadily rising count (time itself) is not a rank."""
    return bool(np.mean(np.diff(v) > 0) > .98 or np.mean(np.diff(v) < 0) > .98)


def _periodic(v: np.ndarray) -> bool:
    """Function of the calendar: the same short sequence comes back."""
    f = v[np.isfinite(v)]
    return any(np.mean(f[p:] == f[:-p]) > .9 for p in (5, 7, 12, 24, 52, 288, 2016) if f.size > 3 * p)


def _over_markets(f, a: np.ndarray) -> np.ndarray:
    """``f`` per row; a row without any value gives nan and no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return f(a, 1)


def link_tests(name: str, X: np.ndarray, Z: np.ndarray, tag: str = "") -> list[dict]:
    out = []
    hs = np.arange(-K, K + 1)
    Mi, _ = curve(X, Z, hs)
    if not np.isfinite(Mi).any():
        return out
    med = lambda a: _over_markets(np.nanmedian, a)
    M = med(Mi)
    if np.isnan(M).any():
        return out
    far = [h for h in range(FAR[0], FAR[1] + 1, 4)]
    n = len(X)
    pairs = float(np.isfinite(X).sum(0).max())
    if n >= 500:
        f = med(curve(X, Z, [-h for h in far] + far)[0])
        n0 = float(np.nanstd(f)) if np.isfinite(f).sum() > 10 else 1 / np.sqrt(max(pairs, 1))
        nq = float(np.nanstd(curve(X, Z, far)[0])) if X.shape[1] > 1 else n0
    else:
        n0 = nq = 1 / np.sqrt(max(pairs, 1))
    n0 = max(n0, .5 / np.sqrt(max(pairs * X.shape[1] ** .5, 1)))
    at = lambda h: float(M[h + K])
    F = M[K + 1:]                                             # h = 1..K
    Q = np.nanquantile(np.abs(Mi[K + 1:]), .9, axis=1) if X.shape[1] >= 5 else np.abs(F)
    add = lambda code, v, lim, h, text, level="SUSPECT": out.append(dict(column=name, level=level, code=code + tag, value=round(float(v), 4), limit=round(float(lim), 4), lead=int(h), text=text))
    lim = max(LIM["R1_m"], LIM["R1_m_n"] * n0)
    j = int(np.argmax(np.abs(F[1:]))) + 2
    if abs(at(j)) > lim:
        add("R1", at(j), lim, j, f"its link with the move {j} bars later is {at(j):+.2f}; without a leak, more than {lim:.2f} is rare")
    elif X.shape[1] >= 5:
        lq, jq = max(LIM["R1_q"], LIM["R1_q_n"] * nq), int(np.argmax(Q[1:])) + 2
        if Q[jq - 1] > lq:
            add("R1", Q[jq - 1], lq, jq, f"its link with the move {jq} bars later is {Q[jq - 1]:.2f}")
    l2 = max(LIM["R2"], LIM["R2_n"] * n0)
    for H in range(2, K):
        b = F[:H]
        if (np.sign(b) == np.sign(b[0])).all() and np.abs(b).min() >= LIM["R2_flat"] * np.abs(b).max() and abs(F[H]) <= LIM["R2_cliff"] * np.abs(b).min() and np.abs(b).min() > l2:
            add("R2", np.abs(b).min(), l2, H, f"its link with later moves is equal for {H} bars and then stops: like a target of {H} bars")
            break
    a, b = F, M[: K + 1][::-1][:K]                             # M(1..K) and M(0), M(-1), ...
    l3 = max(LIM["R3"], LIM["R3_n"] * n0)
    if np.abs(a[1:]).max() > l3 and a.std() > 0 and b.std() > 0 and np.corrcoef(a, -b)[0, 1] > LIM["R3_corr"] and np.linalg.norm(a) >= LIM["R3_size"] * np.linalg.norm(b):
        add("R3", np.abs(a).max(), l3, int(np.argmax(np.abs(a))) + 1, "its link with the future is the mirror image of its link with the past: a filter that uses both sides")
    l4 = max(LIM["R4"], LIM["R4_n"] * n0)
    if abs(F[0]) > LIM["R4_1"] and np.abs(F[1:]).max() > l4:
        add("R4", np.abs(F[1:]).max(), l4, int(np.argmax(np.abs(F[1:]))) + 2, "it knows the next bar and also later ones")
    if abs(F[0]) > LIM["NOTE1"]:
        add("H1", F[0], LIM["NOTE1"], 1, f"its link with the move of the very next bar is {F[0]:+.2f}, too strong for most honest columns (perhaps it was made with the close of that bar)", "NEXT BAR")
    # rare events
    x = X.ravel()
    x = x[np.isfinite(x)]
    if np.unique(x[:100_000]).size > 1:
        for side, th in (("top", np.quantile(x, .95)), ("bottom", np.quantile(x, .05))):
            ev = (X >= th) if side == "top" else (X <= th)
            if side == "top" and th <= np.quantile(x, .5) or side == "bottom" and th >= np.quantile(x, .5):
                ev = (X > th) if side == "top" else (X < th)
            t, i = np.nonzero(ev & np.isfinite(X))
            if t.size < LIM["R5_events"]:
                continue
            best = (0., 0)
            for h in range(2, K + 1):
                q = t + h < n
                g = Z[t[q] + h, i[q]]
                g = g[np.isfinite(g)]
                if g.size >= LIM["R5_events"]:
                    T = float(g.mean())
                    if abs(T) > LIM["R5"] and abs(T) > LIM["R5_se"] * g.std() / g.size ** .5 and abs(T) > abs(best[0]):
                        best = (T, h)
            if best[1]:
                add("R5", best[0], LIM["R5"], best[1], f"after its {side} values the move {best[1]} bars later is {best[0]:+.1f} normal bars on average")
    # change points of step columns
    d, lv, f_, b_ = [], [], [], []
    for i in range(X.shape[1]):
        v = X[:, i]
        g = np.flatnonzero(np.isfinite(v))
        if g.size < 60:
            continue
        w, zz = v[g], np.nan_to_num(Z[g, i])
        s = np.flatnonzero(np.diff(w) != 0) + 1
        if s.size < 20 or np.mean(np.diff(s)) < 1.6:
            continue
        if np.unique(w[s]).size < .5 * s.size:       # a state with few values (price above its average) lasts BECAUSE of the later price
            continue
        cz = np.r_[0., np.cumsum(zz)]
        e, p = np.r_[s[1:], w.size], np.r_[0, s[:-1]]
        lo, hi = s + 2, np.minimum(e, s + 21)               # the bar of the next change does not belong to this value
        hi = np.minimum(hi, w.size)
        ok = (hi > lo) & (s - p >= 2)
        d.append((w[s] - w[s - 1])[ok])
        lv.append(w[s][ok] - np.median(w))
        f_.append(((cz[hi] - cz[np.minimum(lo, w.size)]) / np.sqrt(np.maximum(hi - lo, 1)))[ok])
        b_.append(((cz[s] - cz[np.maximum(p, s - 20)]) / np.sqrt(np.maximum(s - np.maximum(p, s - 20), 1)))[ok])
    if d and sum(map(len, d)) >= 40:
        f_, b_ = np.concatenate(f_), np.concatenate(b_)
        rk = lambda q: pd.Series(q).rank().to_numpy()
        for x in (np.concatenate(d), np.concatenate(lv)):      # the size of the change, or the value itself
            cf, cb = np.corrcoef(rk(x), rk(f_))[0, 1], np.corrcoef(rk(x), rk(b_))[0, 1]
            l6 = max(LIM["R6"], LIM["R6_n"] / np.sqrt(x.size))
            if abs(cf) > l6 and abs(cf) > abs(cb):
                add("R6", cf, l6, 2, "the price moves after the change of this column more than before it. A column that is filled backwards or labelled too early does this, a very strong honest one too")
                break
    return out


def column_findings(columns: dict[str, np.ndarray], close: np.ndarray) -> list[dict]:
    """``columns``: name -> (time, markets); ``close``: (time, markets). Findings, strongest level first."""
    close = np.asarray(close, float).reshape(len(close), -1)
    z = moves(close)
    r = np.vstack([np.full((1, close.shape[1]), np.nan), np.diff(np.log(close), axis=0)])
    zs = [("", z)]
    if z.shape[1] >= 5:
        n = np.isfinite(z).sum(1, keepdims=True)                       # a bar without any price has no mean
        zs.append(("'", z - np.where(n > 0, np.nansum(z, 1, keepdims=True), np.nan) / np.maximum(n, 1)))
    out, flat = [], {}
    for name, X in columns.items():
        X = np.asarray(X, float).reshape(len(close), -1)
        out += fingerprints(name, X, r)
        seen = set()
        for tag, q in zs:
            for f in link_tests(name, X, q, tag):
                if f["code"].rstrip("'") not in seen:
                    seen.add(f["code"].rstrip("'"))
                    out.append(f)
        flat[name] = X
    names = list(flat)
    for a in range(len(names)):                                # F5: exactly no link over the whole table
        for b in range(a + 1, len(names) + 1):
            x, y = flat[names[a]].ravel(), (flat[names[b]] if b < len(names) else r).ravel()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 200 or min(np.unique(x[ok][:5000]).size, np.unique(y[ok][:5000]).size) < 20:
                continue
            if abs(np.corrcoef(x[ok], y[ok])[0, 1]) < 1e-9:
                out.append(dict(column=names[a], level="EXACT", code="F5", value=0., text=f"exactly no link with {names[b] if b < len(names) else 'the return'} over the whole table: fitted on all rows"))
    return sorted(out, key=lambda f: ("PROVEN", "EXACT", "SUSPECT", "NEXT BAR").index(f["level"]))


NOT_TESTABLE = ("publication dates", "revised values", "markets that no longer exist", "most two-sided models and choices made with the whole table: use check_causal")


def hygiene(data) -> dict:
    """``data``: one table (or file) with ``ts``, ``close`` and ``x_`` columns, the whole history and not a part."""
    from .stream import MarketStream, prepare_frame, to_epoch_sec, unsplit

    out = {"findings": [], "tested": [], "not_testable": list(NOT_TESTABLE)}
    if isinstance(data, MarketStream):
        return out
    d, meta = prepare_frame(data, days=None, enforce_min_days=False)
    d = d.assign(close=unsplit(d["close"].to_numpy(float), to_epoch_sec(d["ts"]), meta))                 # a split is not a move
    d = d.drop_duplicates("ts", keep="last").sort_values("ts")
    out["tested"] = sorted(c for c in d.columns if c.startswith("x_") and c != CARRY and pd.api.types.is_numeric_dtype(d[c]))
    if out["tested"]:
        out["findings"] = column_findings({c: d[c].to_numpy(float) for c in out["tested"]}, d["close"].to_numpy(float))
    return out


def sentences(found: dict) -> list[str]:
    """One plain sentence for each column with a finding, for the reports."""
    seen, out = set(), []
    for f in found["findings"]:
        if f["column"] not in seen:
            seen.add(f["column"])
            out.append(f"{f['column']} may know the future: {f['text']}. Check it with mte.check_causal() before you trust this result")
    return out


def warned(findings: list[dict]) -> bool:
    return bool(findings)


class _CannotTest(Exception):
    pass


def _plain(v: pd.Series) -> bool:
    """A column of numbers (true/false, dates, text and categories are compared as they are)."""
    return pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v) and not isinstance(v.dtype, pd.CategoricalDtype)


def _same(a: pd.DataFrame, b: pd.DataFrame, tol: float):
    """First (row position, column) that differs, or None. Numbers may differ by ``tol`` of the usual size of their column."""
    if list(a.columns) != list(b.columns):
        raise _CannotTest("the function gives other columns when it gets other rows")
    best = None
    for c in a.columns:
        if _plain(a[c]) and _plain(b[c]):
            x, y = (pd.to_numeric(q[c]).to_numpy(dtype=float, na_value=np.nan) for q in (a, b))
            seen = np.abs(x[np.isfinite(x) & (x != 0)])
            size = float(np.median(seen)) if seen.size else 0.0
            with np.errstate(invalid="ignore"):
                near = np.abs(x - y) <= tol * np.maximum(size, np.maximum(np.abs(x), np.abs(y)))
                bad = ~(near | (x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            x, y = a[c].astype(object), b[c].astype(object)
            nx, ny = x.isna().to_numpy(), y.isna().to_numpy()
            try:
                bad = (nx != ny) | (~nx & ~ny & np.array([bool(i != j) for i, j in zip(x.where(~nx, None), y.where(~ny, None))], dtype=bool))
            except (TypeError, ValueError):
                raise _CannotTest(f"the values of {c} cannot be compared") from None
        if bad.any() and (best is None or int(np.argmax(bad)) < best[0]):
            best = (int(np.argmax(bad)), c)
    return best


def _run(build, d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The table that ``build`` makes, one row for each row of ``d`` and in the same order."""
    try:
        out = build(d.copy())
    except Exception as e:  # noqa: BLE001
        raise _CannotTest(f"the function stops on a part of the data: {type(e).__name__}: {str(e)[:120]}") from e
    out = out.to_frame() if isinstance(out, pd.Series) else out
    if not isinstance(out, pd.DataFrame) or not out.columns.is_unique:
        raise _CannotTest("the function must give a table with one name for each column")
    if len(out) != len(d):
        raise _CannotTest("the function does not give one row for each input row")
    if d.index.is_unique and out.index.is_unique and not out.index.equals(d.index) and out.index.isin(d.index).all():
        out = out.loc[d.index]                                       # the function has sorted the rows
    out = out.reset_index(drop=True)
    for k in keys:
        if k in out and not out[k].astype(object).reset_index(drop=True).equals(d[k].astype(object).reset_index(drop=True)):
            raise _CannotTest(f"the function changes {k} or the order of the rows; give the rows back in the order of the input, or keep their index")
    return out


def _own_series(v: pd.Series) -> bool:
    """Looks like a finished series (many different values, up and down), not like a calendar or a counter."""
    if not _plain(v):
        return False
    x = v.dropna()
    return len(x) > 20 and x.nunique() > 0.5 * len(x) and not x.is_monotonic_increasing and not x.is_monotonic_decreasing


def check_causal(build, data: pd.DataFrame, cuts="auto", tol: float = 1e-9, seed: int = 0, time: str = "ts",
                 side: dict | None = None, asof=0, max_side_cuts: int = 120) -> dict:
    """Runs ``build`` again on shortened and on changed data. A value that changes when later rows change knows the future.

    ``build`` gets a table and gives back a table with one row for each input row. The answer is LOOKAHEAD, NO_LOOKAHEAD_FOUND or
    CANNOT_TEST with a reason. ``not_checked`` names new columns that never react to the data, for example the day of the week: this test
    says nothing about them.

    ``side``: other tables with their own publication time, ``{name: (table, time column)}``. Then ``build(data, tables)`` gets
    them too and they are cut like the data: a side row may reach a price row only if its time is at or before the time of the
    price row plus ``asof`` (for example "15:30:00" for daily rows dated at midnight). Without ``side`` a table that ``build``
    reads itself is never cut, and a wrong join date divided by a price passes."""
    try:
        if side is not None:
            return _check_side(build, data, side, cuts, tol, seed, time, asof, max_side_cuts)
        return _check(build, data, cuts, tol, seed, time)
    except _CannotTest as e:
        return {"result": "CANNOT_TEST", "why": str(e)}


def _check(build, data: pd.DataFrame, cuts, tol: float, seed: int, time: str) -> dict:
    g = np.random.default_rng(seed)
    dated = isinstance(data.index, pd.DatetimeIndex)
    data = data if dated else data.reset_index(drop=True)
    ts = data[time].to_numpy() if time in data else data.index.to_numpy() if dated else np.arange(len(data))
    num = [c for c in data.columns if c != time and _plain(data[c])]
    flags = [c for c in data.columns if c != time and data[c].dtype == bool]
    keys = [c for c in data.columns if c == time or c not in num + flags]

    def noisy(m: np.ndarray) -> pd.DataFrame:
        new = {}
        for c in num:
            x = data[c].to_numpy(dtype=float, na_value=np.nan)
            y = np.where(m, x * np.exp(g.normal(0, 0.5, len(x))) + g.normal(0, 1e-3, len(x)), x)
            new[c] = np.where(m, np.round(y), data[c].to_numpy()).astype(data[c].dtype) if isinstance(data[c].dtype, np.dtype) and data[c].dtype.kind in "iu" else y
        for c in flags:
            new[c] = data[c].to_numpy() ^ (m & (g.random(len(m)) < 0.5))
        return data.assign(**new)

    full = _run(build, data, keys)
    if _same(full, _run(build, data, keys), tol):
        raise _CannotTest("the function is not repeatable")
    other = _run(build, noisy(np.ones(len(data), bool)), keys)
    if list(other.columns) != list(full.columns):
        raise _CannotTest("the function gives other columns when it gets other rows")
    still = [c for c in full.columns if _same(full[[c]], other[[c]], tol) is None]
    if len(still) == len(full.columns):
        raise _CannotTest("the function ignores the data that it gets; it may read a file itself")
    made = [c for c in still if c not in keys]
    outside = [c for c in made if _own_series(full[c])]
    u = np.unique(ts)
    n = len(u)
    early: list[int] = []
    if isinstance(cuts, str) and cuts == "all":
        ks = list(range(1, n))
    elif isinstance(cuts, str):
        ks, early = _price_cuts(data, num, ts, u, g)
    else:
        ks = list(cuts)
    ks = sorted({int(k) for k in ks if 2 <= k < n})
    for k in sorted({*ks, *early}):
        before = ts < u[k]
        for form in ("cut", "changed") if k in ks else ("changed",):         # near the start a function may need more rows: only change later ones
            try:
                new = _run(build, data[before], keys) if form == "cut" else _run(build, noisy(~before), keys)[before].reset_index(drop=True)
            except _CannotTest as e:
                if form == "cut" and k < n // 3 and isinstance(e.__cause__, Exception):
                    continue
                raise
            old = full[before].reset_index(drop=True)
            if form == "cut":                                        # too few rows for this function: an empty column shows nothing
                some = [c for c in new.columns if new[c].notna().any() or not old[c].notna().any()]
                old, new = old[some], new[some]
            bad = _same(old, new, tol)
            if bad:
                t_bad = ts[before][bad[0]]
                return {"result": "LOOKAHEAD", "column": bad[1], "first_row": str(t_bad), "cut": str(u[k]), "reach": int(k - np.searchsorted(u, t_bad)), "form": form}
    if outside:
        raise _CannotTest(f"{', '.join(map(str, outside[:5]))} never changes when the data changes: it was made outside the function")
    return {"result": "NO_LOOKAHEAD_FOUND", "cuts": len({*ks, *early}), **({"not_checked": made} if made else {})}


def _price_cuts(data: pd.DataFrame, num: list, ts: np.ndarray, u: np.ndarray, g: np.random.Generator) -> tuple[list, list]:
    """The automatic cuts on the price times: the end, holes, calendar gaps and 16 random rows; and early rows for warm-up."""
    n = len(u)
    ks = [n - 1, n - 2, n - 5, n - 21]
    gaps = np.flatnonzero(data[num].isna().any(axis=1).to_numpy())
    if gaps.size:
        ks += list(np.searchsorted(u, ts[g.choice(gaps, min(14, gaps.size), replace=False)]) + 1)
    if n > 10:
        step = np.diff(u.astype("int64") if u.dtype.kind == "M" else u)
        ks += list(np.flatnonzero(step > 1.5 * np.median(step))[:: max(1, (step > 1.5 * np.median(step)).sum() // 6)][:6] + 1)
    ks += list(g.integers(n // 4, n, 16))
    return ks, [k for k in (2, 5, 10, 20, 50, 100, 200) if k < n // 4]


def _clock(v) -> tuple[np.ndarray, str]:
    """Times as whole nanoseconds (UTC for times with a zone) and the kind of time."""
    v = pd.Series(v)
    if v.isna().any():
        raise _CannotTest(f"{v.name or 'a time column'} has rows without a time")
    if isinstance(v.dtype, pd.DatetimeTZDtype):
        return v.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]").astype("int64"), "dates with a zone"
    if pd.api.types.is_datetime64_dtype(v):
        return v.to_numpy("datetime64[ns]").astype("int64"), "dates without a zone"
    if pd.api.types.is_numeric_dtype(v):
        return v.to_numpy("float64"), "numbers"
    raise _CannotTest(f"give {v.name or 'the time column'} as dates or numbers")


def _noisy(t: pd.DataFrame, m: np.ndarray, g: np.random.Generator, skip: str) -> pd.DataFrame:
    """The rows in ``m`` get other numbers and other true/false values. Other rows and other types stay as they are."""
    new = {}
    for c in t.columns:
        v = t[c]
        if c == skip:
            continue
        if v.dtype == bool:
            new[c] = v.to_numpy() ^ (m & (g.random(len(m)) < 0.5))
        elif _plain(v):
            x = v.to_numpy(dtype=float, na_value=np.nan)
            y = x * np.exp(g.normal(0, 0.5, len(x))) + g.normal(0, 1e-3, len(x))
            if pd.api.types.is_integer_dtype(v):                       # large ids of kept rows must not pass through float
                w = v.copy()
                hit = m & ~v.isna().to_numpy()
                w[hit] = np.round(y[hit]).astype("int64")
                new[c] = w
            else:
                new[c] = np.where(m, y, x)
    return t.assign(**new)


def _repeats(v: pd.Series) -> bool:
    try:
        return v.nunique() < len(v)
    except TypeError:                                                  # cells that hold lists
        return False


def _arrivals(u: np.ndarray, tables: dict, known: dict, g: np.random.Generator, limit: int) -> list[int]:
    """Cuts just before side rows arrive (``k`` = number of price times that may not see the row; ``len(u)`` = after the
    last price row). Rows that look like a new version of an earlier row go first: restatements are few and easy to miss."""
    first, rest = [], []
    for name, (t, col) in tables.items():
        k = np.searchsorted(u, known[name], side="left")
        key = [c for c in t.columns if c != col and not pd.api.types.is_float_dtype(t[c]) and t[c].dtype != bool and _repeats(t[c])]
        again = t.iloc[np.argsort(known[name], kind="stable")].duplicated(key).sort_index(kind="stable").to_numpy() if key and t.index.is_unique else np.zeros(len(t), bool)
        first += list(k[again])
        rest += list(k)
    pick = lambda a, n: list(g.choice(a, n, replace=False)) if len(a) > n else list(a)
    a = np.unique([k for k in first if 1 <= k <= len(u)])
    out = set(pick(a, limit // 2))
    b = np.setdiff1d([k for k in rest if 1 <= k <= len(u)], list(out))
    out |= set(pick(b, limit - len(out)))
    if any((known[n] > u[-1]).any() for n in tables):
        out.add(len(u))
    return sorted(int(k) for k in out)


def _check_side(build, data, side, cuts, tol, seed, time, asof, max_side_cuts) -> dict:
    if not isinstance(side, dict) or not side or not all(isinstance(s, (tuple, list)) and len(s) == 2 and isinstance(s[0], pd.DataFrame) for s in side.values()):
        raise _CannotTest('give side as {"name": (table, "time column")}')
    g = np.random.default_rng(seed)
    dated = isinstance(data.index, pd.DatetimeIndex)
    data = data if dated else data.reset_index(drop=True)
    stamp = data[time] if time in data else pd.Series(data.index if dated else np.arange(len(data)), name=time)
    ts, kind = _clock(stamp)
    midnight = not asof and kind != "numbers" and bool((pd.to_datetime(stamp).dt.normalize() == stamp).all())
    if asof:
        try:
            a = str(asof)
            ts = ts + (float(asof) if kind == "numbers" else pd.Timedelta(a + ":00" if a.count(":") == 1 else asof).value)
        except (ValueError, TypeError) as e:
            raise _CannotTest(f'asof {asof!r} is not a time after the row, for example "15:30:00"') from e
    tables, known = {}, {}
    for name, spec in side.items():
        t, col = spec
        if col not in t:
            raise _CannotTest(f"the side table {name} has no column {col}")
        tables[name] = (t.reset_index(drop=True), col)
        known[name], other = _clock(t[col])
        if other != kind:
            raise _CannotTest(f"the times of the data are {kind} but those of {name} are {other}")
    num = [c for c in data.columns if c != time and _plain(data[c])]
    flags = [c for c in data.columns if c != time and data[c].dtype == bool]
    keys = [c for c in data.columns if c == time or c not in num + flags]
    whole = {n: t for n, (t, _) in tables.items()}

    def run(d, t):
        return _run(lambda x: build(x, {n: v.copy() for n, v in t.items()}), d, keys)

    def upto(T):
        return {n: t[known[n] <= T] for n, t in whole.items()}

    def changed(T):                                                    # T None: every row
        return {n: _noisy(t, np.ones(len(t), bool) if T is None else known[n] > T, g, tables[n][1]) for n, t in whole.items()}

    full = run(data, whole)
    if _same(full, run(data, whole), tol):
        raise _CannotTest("the function is not repeatable")
    other = run(_noisy(data, np.ones(len(data), bool), g, time), changed(None))
    if list(other.columns) != list(full.columns):
        raise _CannotTest("the function gives other columns when it gets other rows")
    still = [c for c in full.columns if _same(full[[c]], other[[c]], tol) is None]
    unused = []
    for n in whole:                                                    # does the function react when this table is empty?
        try:
            empty = run(data, {**whole, n: whole[n].iloc[:0]})
        except _CannotTest:
            continue
        if list(empty.columns) != list(full.columns):
            continue
        moved = [c for c in full.columns if _same(full[[c]], empty[[c]], tol) is not None]
        still = [c for c in still if c not in moved]
        if not moved:
            unused.append(n)
    if len(unused) == len(whole):
        raise _CannotTest("the function does not use the side tables that it gets; it may read a file itself")
    if len(still) == len(full.columns):
        raise _CannotTest("the function ignores the data that it gets; it may read a file itself")
    made = [c for c in still if c not in keys]
    outside = [c for c in made if _own_series(full[c])]

    u = np.unique(ts)
    n = len(u)
    early: list[int] = []
    at_rows: list[int] = []
    if isinstance(cuts, str) and cuts == "all":
        ks = list(range(1, n + 1))
    elif isinstance(cuts, str):
        ks, early = _price_cuts(data, num, ts, u, g)
        at_rows = _arrivals(u, tables, known, g, max_side_cuts)
    else:
        ks = list(cuts)
    ks = sorted({int(k) for k in ks if 2 <= k < n} | ({n} if isinstance(cuts, str) and cuts == "all" else set()))

    def found(bad, before, k, form):
        i = int(np.flatnonzero(before)[bad[0]])
        T = u[k - 1]
        blame = []
        for name in whole:
            try:
                alone = run(data, {**whole, name: whole[name][known[name] <= T]})
            except _CannotTest:
                continue
            if list(alone.columns) == list(full.columns) and _same(full[before].reset_index(drop=True), alone[before].reset_index(drop=True), tol):
                blame.append(name)
        cut = str(stamp.iloc[int(np.flatnonzero(ts == u[k])[0])]) if k < n else "after the last row"
        return {"result": "LOOKAHEAD", "column": bad[1], "first_row": str(stamp.iloc[i]), "cut": cut,
                "reach": int(k - np.searchsorted(u, ts[i])), "form": form, **({"table": blame} if blame else {}),
                **({"hint": "the rows are dated at midnight, so a side row of the same day counts as later; if you decide later in the day, give asof, "
                            'for example asof="15:30:00"'} if midnight and blame else {})}

    for k in sorted({*ks, *early, *at_rows}):
        before = ts < u[k] if k < n else np.ones(len(ts), bool)
        T = u[k - 1]
        forms = ["side"]
        if k < n and (k in ks or k in early):
            forms = (["cut"] if k in ks else []) + ["changed", "side"]
        for form in forms:
            try:
                if form == "cut":
                    new = run(data[before], upto(T))
                elif form == "changed":
                    new = run(_noisy(data, ~before, g, time), changed(T))[before].reset_index(drop=True)
                else:
                    new = run(data, upto(T))[before].reset_index(drop=True)
            except _CannotTest as e:
                if form != "changed" and k < n // 3 and isinstance(e.__cause__, Exception):
                    continue
                raise
            old = full[before].reset_index(drop=True)
            if form == "cut":                                          # too few price rows: an empty column shows nothing
                some = [c for c in new.columns if new[c].notna().any() or not old[c].notna().any()]
                old, new = old[some], new[some]
            bad = _same(old, new, tol)
            if bad:
                return found(bad, before, k, form)
    if outside:
        raise _CannotTest(f"{', '.join(map(str, outside[:5]))} never changes when the data changes: it was made outside the function")
    return {"result": "NO_LOOKAHEAD_FOUND", "cuts": len({*ks, *early, *at_rows}), "side": sorted(whole),
            **({"not_checked": made} if made else {}), **({"not_used": unused} if unused else {})}

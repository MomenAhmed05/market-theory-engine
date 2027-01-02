"""The door for user tables: understand the usual ways to write a price table, repair only clear faults, and say what was done.

A table that already has readable times and plain numbers comes out unchanged. Every change or doubt is one sentence in
``df.attrs["notes"]``; reports print these sentences.
"""

from __future__ import annotations

import io
import pathlib
import re
import warnings

import numpy as np
import pandas as pd

TIME_NAMES = ("ts", "timestamp", "time", "datetime", "date")
MORE_TIME = ("date time", "date/time", "datetime_utc", "time_utc", "timestamp_utc", "open_time", "open time", "trade_date", "trading day", "day", "dt")
MORE_CLOSE = ("closing price", "close price", "close_price", "closeprice", "px_last", "last", "last price", "last_price", "price", "settle",
              "settlement", "settlement price", "settle_price", "c", "adj close", "adj_close", "adjusted close", "value")
NUMBERS = ("close", "ret", "open", "high", "low", "volume", "flow", "oi")
SPLITS = (2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100, 1000)
REVERSE = (3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100, 200)       # usual reverse splits, then the rarer ones
REVERSE_RARE = (7, 9, 16, 18, 35, 60, 75, 80, 125, 150, 250)
LEFT_OUT = "The split is taken out of the return"
KEPT = "It is kept; use adjusted prices if it is not real"
_D3 = re.compile(r"^\s*(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{1,4})")


def read_text(path: pathlib.Path) -> tuple[pd.DataFrame, list[str]]:
    """CSV with comma, semicolon, tab or bar between the cells."""
    raw = path.read_bytes()
    if not raw.strip():
        raise ValueError(f"{path.name}: the file is empty")
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path, sep="\t"), []
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    try:
        head = raw[:65536].decode(enc, errors="ignore").splitlines()
        raw.decode(enc)
    except UnicodeDecodeError:
        enc = "latin-1"
        head = raw[:65536].decode(enc).splitlines()
    first = next((x for x in head if x.strip()), "")
    sep = max(",;\t|", key=lambda c: (first.count(c), c == ","))
    if sep == "," and enc == "utf-8-sig":
        return pd.read_csv(path), []
    return pd.read_csv(io.BytesIO(raw), sep=sep, encoding=enc), ([f"cells are separated by {sep!r}"] if sep != "," else [])


def numbers(x: pd.Series, name: str, notes: list[str]) -> pd.Series:
    """Plain numbers from text such as ``$1,234.50``, ``1.234,50`` or ``(3.2)``. Numeric columns come back unchanged."""
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
        return x
    s = x.astype("string").str.strip()
    s = s.mask(s.str.lower().isin(["", "-", "--", "na", "n/a", "#n/a", "nan", "null", "none", "."]))
    plain = pd.to_numeric(s, errors="coerce")
    if plain.isna().equals(s.isna()):
        return plain.astype(float)
    odd = plain.isna() & s.notna()
    if odd.sum() <= 0.05 * max(int(s.notna().sum()), 1) and not s[odd].str.contains(r"\d", regex=True).any():
        notes.append(f"column {name!r}: {int(odd.sum())} cell{'s are' if odd.sum() > 1 else ' is'} not a number and left out, for example {str(s[odd].iloc[0])!r}")
        return plain.astype(float)
    t = s.str.replace(r"[^\d.,()eE+\-]", "", regex=True)
    neg = t.str.match(r"^\(.*\)$").fillna(False)
    t = t.str.replace(r"[()]", "", regex=True)
    some = t.dropna()
    both = some[some.str.contains(",", regex=False) & some.str.contains(".", regex=False)]
    only = some[some.str.contains(",", regex=False) & ~some.str.contains(".", regex=False)]
    if len(both):
        decimal_comma = bool((both.str.rfind(",") > both.str.rfind(".")).mean() > 0.5)
    else:
        decimal_comma = bool(len(only) and (~only.str.match(r"^[+-]?\d{1,3}(,\d{3})+$")).any())
    t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if decimal_comma else t.str.replace(",", "", regex=False)
    v = pd.to_numeric(t, errors="coerce").astype(float)
    v = v.where(~neg, -v)
    bad = v.isna() & s.notna()
    if bad.sum() > 0.05 * max(int(s.notna().sum()), 1):
        raise ValueError(f"column {name!r} is not readable as numbers, for example {str(s[bad].iloc[0])!r}")
    notes.append(f"column {name!r} was text and is read as numbers, for example {str(s.dropna().iloc[0])!r} = {v.dropna().iloc[0]:g}")
    return v


def times(x: pd.Series, notes: list[str]) -> pd.Series:
    """Times from ISO text, day-first text, compact dates (20240131) or Unix numbers of any unit. Readable times stay unchanged."""
    if pd.api.types.is_datetime64_any_dtype(x):
        return x
    num = x if pd.api.types.is_numeric_dtype(x) else pd.to_numeric(x, errors="coerce")
    if num.notna().all() and len(num):
        m = float(np.median(np.asarray(num, dtype=float)))
        if 19_000_101 <= m <= 21_001_231 and (np.asarray(num) % 100 <= 31).all():
            return pd.to_datetime(num.astype("int64").astype(str), format="%Y%m%d", errors="coerce", utc=True)
        for lo, unit, word in ((1e8, "s", "seconds"), (1e11, "ms", "milliseconds"), (1e14, "us", "microseconds")):
            if lo <= m < lo * 1e3:
                notes.append(f"times are Unix {word}")
                return pd.to_datetime(num, unit=unit, utc=True)
        return x
    with warnings.catch_warnings(record=True) as slow:                # pandas could not guess the format from the first time
        warnings.simplefilter("always")
        d = pd.to_datetime(x, utc=True, errors="coerce")
    if d.notna().all():
        p = x.astype("string").str.extract(_D3.pattern)
        a, b = pd.to_numeric(p[0], errors="coerce"), pd.to_numeric(p[1], errors="coerce")
        if p.notna().all(axis=None) and (a <= 12).all() and (b <= 12).all() and a.nunique() > 1 and b.nunique() > 1:
            notes.append(f"dates such as {str(x.iloc[0])!r} are read as month first; write 2024-01-31 if the day comes first")
        return d if slow else x
    d = pd.to_datetime(x, utc=True, errors="coerce", dayfirst=True, format="mixed")
    p = x.astype("string").str.extract(_D3.pattern)
    a, b = pd.to_numeric(p[0], errors="coerce"), pd.to_numeric(p[1], errors="coerce")
    if d.notna().all() and ((a > 12) & (a <= 31)).any() and not (b > 12).any():
        notes.append(f"dates are written with the day first, for example {str(x.iloc[0])!r}")
        return d
    return x


def reverse_size(i: int, wide: np.ndarray, dt: np.ndarray, gap: np.ndarray | None, volume: np.ndarray | None) -> float | None:
    """The size of the reverse split (fewer shares, a higher price) behind the rise ``i``, or None when it can be a real rise.

    A real rise by a factor of 2.5 or more brings many more traded shares. After a reverse split there are fewer shares, so fewer
    are traded, while the money traded stays in its usual range. This also holds for stocks that move wildly, where the signs in
    ``split_size`` say nothing. The opening price shows the ratio only roughly, so it can be a neighbour such as 9 for 10. A long
    pause in trading gives no answer. ``dt``: time since the bar before. Only this bar and earlier ones are used."""
    if gap is None or volume is None or i < 20 or not np.isfinite(gap[i]) or gap[i] < np.log(2.5):
        return None
    same = np.flatnonzero(wide[:i] == wide[i])[-60:]
    if same.size < 3 or dt[i] > 4.0 * np.median(dt[same]) or not (np.isfinite(volume[i]) and volume[i] > 0):
        return None
    usual = max(float(np.nanmedian(np.r_[volume[i - 5 : i], 0.0])), float(np.nanmedian(np.r_[volume[same[-5:]], 0.0])))
    if usual <= 0:
        return None
    less = np.log(volume[i] / usual)
    if less > -0.1 * gap[i] or less + gap[i] > 2.5:
        return None
    return float(min((*REVERSE, *REVERSE_RARE), key=lambda k: abs(gap[i] - np.log(k)) + (0.055 if k in REVERSE_RARE else 0.0)))


def split_size(i: int, g: np.ndarray, wide: np.ndarray, gap: np.ndarray | None, span: np.ndarray | None, volume: np.ndarray | None) -> float | None:
    """The size of the split behind move ``i``, or None when it can be a real move.

    A split moves the price by a simple ratio and nothing else happens: the bar opens at the new price, its range is usual and,
    counted in new shares, so is its volume. A crash close to 2 to 1 comes with a wide bar or 5 to 100 times the usual volume. A
    table without open, high, low or volume cannot show this, so there only 7 to 1 and more is taken as a split. The limits
    were chosen on real splits and crashes of 129 US stocks and checked on 129 others.
    Only this bar and earlier ones are used, so a forecast never depends on later bars. All inputs are logs, except volume."""
    past = np.flatnonzero(wide[:i] == wide[i])[-60:]                     # moves of the same kind: over a closed market, or not
    x = abs(float(g[i]))
    if past.size < 20 or x < np.log(1.4) or (np.abs(g[past]) > np.log(1.35)).any():
        return None
    sd = max(1.4826 * float(np.median(np.abs(g[past] - np.median(g[past])))), float(np.quantile(np.abs(g[past]), 0.9)) / 1.645, 5e-4)
    q = min((1.5, *SPLITS), key=lambda k: abs(x - np.log(k)))
    if sd > 0.06 or abs(x - np.log(q)) > 3.0 * sd:
        return None
    if gap is not None and np.isfinite(gap[i]) and abs(gap[i] * np.sign(g[i]) - np.log(q)) > 4.0 * sd:
        return None
    if span is not None and np.isfinite(span[i]) and span[i] > 4.0 * max(float(np.nanmedian(np.r_[span[past], 0.0])), 5e-4):
        return None
    usual = float(np.nanmedian(np.r_[volume[past], 0.0])) if volume is not None else 0.0
    seen = usual > 0 and np.isfinite(volume[i]) and volume[i] > 0
    if seen and volume[i] * np.exp(g[i]) > 2.5 * usual:
        return None
    full = seen and gap is not None and span is not None and np.isfinite(gap[i]) and np.isfinite(span[i])
    return float(q) if full or q >= 7 else None


def prices(c: pd.Series, notes: list[str], when: pd.Series, more: pd.DataFrame | None = None, own_ret: bool = False,
           splits: list | None = None) -> pd.Series:
    """Take out impossible prices and single broken prices; find splits and name other large jumps.

    Prices stay as they are at a split. ``splits`` collects (time, ratio of the price, sure or only possible).
    ``more``: open, high, low and volume, as far as the table has them. ``own_ret``: the table has its own returns."""
    v = c.to_numpy(dtype=float).copy()
    day = lambda i: str(pd.Timestamp(when.iloc[i]))[:16]
    zero = np.isfinite(v) & (v <= 0)
    if zero.any():
        notes.append(f"{int(zero.sum())} prices are zero or negative (first at {day(int(np.flatnonzero(zero)[0]))}) and are left out")
        v[zero] = np.nan
    k = np.flatnonzero(np.isfinite(v))
    if k.size > 1 and np.ptp(v[k]) == 0:
        notes.append("the price never changes")
    if k.size > 3:
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.diff(np.log(v[k]))
        spike = np.flatnonzero((np.abs(g[:-1]) > np.log(3)) & (np.abs(g[:-1] + g[1:]) < np.log(1.2))) + 1
        if spike.size:
            notes.append(f"{spike.size} single broken price{'s' if spike.size > 1 else ''} left out (more than 3 times off for one bar, first at {day(k[spike[0]])})")
            v[k[spike]] = np.nan
            k = np.delete(k, spike)
            g = np.diff(np.log(v[k]))
        big = np.flatnonzero(np.abs(g) > np.log(1.4))
        if big.size:
            dt = np.diff(pd.DatetimeIndex(when.iloc[k]).as_unit("s").asi8)
            wide = dt > 1.5 * np.median(dt)
            col = lambda x: None if more is None or x not in more else more[x].to_numpy(dtype=float)[k]
            with np.errstate(divide="ignore", invalid="ignore"):
                gap = None if col("open") is None else np.log(col("open"))[1:] - np.log(v[k])[:-1]
                span = None if col("high") is None or col("low") is None else (np.log(col("high")) - np.log(col("low")))[1:]
            vol = None if col("volume") is None else col("volume")[1:]
        said = 0
        for i in big:
            f = float(np.exp(abs(g[i])))
            back = reverse_size(int(i), wide, dt, gap, vol) if g[i] > 0 else None
            q = back or split_size(int(i), g, wide, gap, span, vol)
            if q and g[i] > 0 and vol is not None and i > 0 and 0 < vol[i] >= np.nanmedian(np.r_[vol[max(0, i - 5) : i], 0.0]):
                back = q = None                                            # a rise with more traded shares is a real one
            near = min((1.5, *SPLITS), key=lambda z: abs(np.log(f / z)))
            maybe = abs(np.log(f / near)) < 0.06
            if q is None and f <= 1.85 and not (near == 1.5 and abs(np.log(f / 1.5)) < 0.03):
                continue
            said += 1
            if splits is not None and not own_ret and (q is not None or maybe):
                z = q or near
                splits.append((str(pd.Timestamp(when.iloc[k[i + 1]])), float(z if g[i] > 0 else 1.0 / z), q is not None))
            word = f"the price {'rises' if g[i] > 0 else 'falls'} by a factor of {f:.3g} at {day(k[i + 1])}"
            size = "3 to 2" if (q or near) == 1.5 else f"{q or near:g} to 1"
            if q is None:
                text = f"{word}: {f'close to {size}, maybe a split' if maybe else 'check it'}. {KEPT}"
            elif own_ret:
                text = f"{word}: a split of {size}. The table has its own returns, and they are used as they are"
            elif back:
                text = f"{word}: a reverse split of about {q:g} to 1. {LEFT_OUT}; use adjusted prices for the exact ratio"
            else:
                text = f"{word}: a split of {size}. {LEFT_OUT}"
            if said <= 5 or q is not None:                                 # a split that is taken out is always named
                notes.append(text)
    return pd.Series(v, index=c.index)


def tidy(df: pd.DataFrame, notes: list[str] | None = None) -> pd.DataFrame:
    """A copy of the table with standard names, numbers and times. ``attrs["notes"]`` lists what was changed or looks wrong."""
    if "notes" in df.attrs:                                    # already done
        return df.copy()
    notes = list(notes or [])
    rows, splits = len(df), []
    df = df.copy()
    low = {str(c).strip().lower(): c for c in df.columns}
    if not any(k in low for k in TIME_NAMES):
        c = next((low[k] for k in MORE_TIME if k in low), None)
        if c is None and isinstance(df.index, pd.DatetimeIndex):
            df.insert(0, "ts", df.index)
            df = df.reset_index(drop=True)
        elif c is not None:
            df = df.rename(columns={c: "ts"})
            notes.append(f"column {str(c)!r} is used as the time")
    if "close" not in low and "ret" not in low:
        c = next((low[k] for k in MORE_CLOSE if k in low), None)
        if c is not None:
            df = df.rename(columns={c: "close"})
            notes.append(f"column {str(c)!r} is used as the price")
    low = {str(c).strip().lower(): c for c in df.columns}
    t = next((low[k] for k in TIME_NAMES if k in low), None)
    if t is not None and len(df):
        empty = df[t].isna() | (df[t].astype("string").str.strip() == "").fillna(True) if df[t].dtype == object or str(df[t].dtype).startswith("str") else df[t].isna()
        if empty.any() and empty.sum() <= max(3, 0.01 * len(df)):
            notes.append(f"{int(empty.sum())} rows without a time are left out")
            df = df[~empty].reset_index(drop=True)
        df[t] = times(df[t], notes)
    for k, c in low.items():
        if k in NUMBERS or k.startswith(("x_", "cal_")) or k == "caldays":
            try:
                df[c] = numbers(df[c], str(c), notes)
            except ValueError as e:
                if k in ("close", "ret"):
                    raise
                notes.append(f"{e}; the column is left out")      # an extra column must not stop the whole run
                df = df.drop(columns=c)
    if "close" in low and t is not None and len(df):
        w = pd.to_datetime(df[t], utc=True, errors="coerce")
        if w.notna().all():
            o = np.argsort(w.to_numpy(), kind="stable")
            more = pd.DataFrame({x: pd.to_numeric(df[low[x]], errors="coerce").to_numpy(dtype=float)[o]
                                 for x in ("open", "high", "low", "volume") if x in low and low[x] in df.columns})
            v = prices(df[low["close"]].iloc[o], notes, w.iloc[o], more, "ret" in low, splits)
            if not np.array_equal(v.to_numpy(), df[low["close"]].iloc[o].to_numpy(dtype=float), equal_nan=True):
                inv = np.empty_like(o)
                inv[o] = np.arange(o.size)
                df[low["close"]] = v.to_numpy(dtype=float)[inv]
    df.attrs.update(notes=notes, rows=rows, splits=splits)
    return df

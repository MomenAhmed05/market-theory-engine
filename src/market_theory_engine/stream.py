"""Pandas 2 & 3 proof in-memory market stream representation.

All timestamp arithmetic uses explicit UTC epoch seconds (int64), immune to pandas 2 (ns) vs
pandas 3 (us) internal datetime resolution differences. Zero temporary parquet round-trips.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pathlib

import numpy as np
import pandas as pd

from .intake import KEPT, LEFT_OUT, read_text, tidy
from .config import DEFAULT_DAYS, MIN_DAYS, PRESAMPLE_DAYS

ZONES = {"NY": "America/New_York", "LON": "Europe/London"}
TABLES = (".parquet", ".pq", ".csv", ".tsv", ".txt")
TS_NAMES = ("ts", "timestamp", "time", "datetime", "date")
BASE_STEP_SEC = 300  # 5-minute canonical grid


def to_epoch_sec(ts_index: pd.DatetimeIndex) -> np.ndarray:
    """Convert any DatetimeIndex to UTC int64 epoch seconds (pandas 2 ns & pandas 3 us safe)."""
    idx = pd.DatetimeIndex(ts_index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    if hasattr(idx, "as_unit"):
        return np.asarray(idx.as_unit("s").asi8, dtype=np.int64)
    # Fallback for very old pandas
    return (idx.tz_localize(None).to_numpy(dtype="datetime64[s]").astype(np.int64))


def day_index_from_ts(ts_index: pd.DatetimeIndex) -> np.ndarray:
    """UTC integer day number per timestamp (pandas 2 & 3 safe)."""
    return to_epoch_sec(ts_index) // 86_400


def infer_bar_steps(ts_index: pd.DatetimeIndex) -> int:
    """Infer native bar spacing in units of 5-minute base steps (pandas 2 & 3 safe)."""
    if len(ts_index) <= 2:
        return 1
    sec = to_epoch_sec(ts_index)
    diffs = np.diff(sec)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return 1
    return max(1, int(round(_spacing(diffs) / float(BASE_STEP_SEC))))


def _spacing(diffs: np.ndarray) -> float:
    """Seconds between two bars: the median gap. When many bars are missing the median is too long; then the most common
    shorter gap counts, if at least a quarter of all gaps have it."""
    mid = float(np.median(diffs))
    v, n = np.unique(diffs, return_counts=True)
    k = int(np.argmax(n))
    return float(v[k]) if v[k] < mid and n[k] >= 0.25 * diffs.size else mid


def _local_tod(grid: pd.DatetimeIndex, tz: str) -> np.ndarray:
    loc = grid.tz_convert(tz)
    return np.asarray(loc.hour * 12 + loc.minute // 5, dtype=np.int64)


def _read_any(data) -> tuple[pd.DataFrame, str]:
    if isinstance(data, pd.DataFrame):
        return tidy(data), "data"
    if not isinstance(data, (str, pathlib.Path)):
        raise TypeError(f"data must be a table (DataFrame) or the path of a file, not {type(data).__name__}")
    path = table_path(data)
    if path.suffix.lower() in (".parquet", ".pq"):
        try:
            df, notes = pd.read_parquet(path), None
        except (ValueError, OSError) as e:                      # pyarrow errors belong to both kinds
            raise ValueError(f"{path.name}: not a readable parquet file") from e
    else:
        try:
            df, notes = read_text(path)
        except pd.errors.ParserError as e:
            raise ValueError(f"{path.name}: not a readable table ({str(e).strip().splitlines()[-1]})") from e
    return tidy(df, notes), path.stem


def table_path(source, hint: str = "for a coin, use its symbol: mte check BTCUSDT") -> pathlib.Path:
    """The path of a table file, or one clear sentence why it cannot be used."""
    p = pathlib.Path(source)
    if not p.exists():
        raise FileNotFoundError(f"file not found: {p}" + ("" if p.suffix else f"; {hint}"))
    if p.is_dir():
        some = any(q.suffix.lower() in TABLES for q in p.iterdir())
        raise ValueError(f"{p} is a folder; give one file" if some else f"no .csv or .parquet file in folder {p}")
    if p.suffix.lower() not in TABLES:
        raise ValueError(f"{p.name}: not a .csv, .tsv or .parquet file")
    return p


def _join(work: pd.DataFrame) -> pd.DataFrame:
    """Bars below five minutes -> 5-minute bars, each named by its start."""
    g = work["ts"].dt.floor("5min")
    how = {c: "last" for c in work.columns if c != "ts"}
    how.update({c: f for c, f in (("open", "first"), ("high", "max"), ("low", "min")) if c in how})
    w = work.assign(_w=work["volume"].where(work["flow"].notna(), np.nan).fillna(0.0), ret=np.log1p(work["ret"]) if "ret" in work else np.nan)
    w["_f"] = w["_w"] * w["flow"].fillna(0.0)
    out = w.groupby(g).agg(how | {"ret": "last"})
    s = w.groupby(g)[["_w", "_f", "volume", "ret"]].sum(min_count=1)
    out["volume"] = s["volume"]
    out["flow"] = (s["_f"] / s["_w"].where(s["_w"] > 0)).fillna(w.groupby(g)["flow"].mean())
    if "ret" in work:
        out["ret"] = np.expm1(s["ret"])
    else:
        out = out.drop(columns="ret")
    return out.rename_axis("ts").reset_index()[list(work.columns)]


@dataclass
class MarketStream:
    """In-memory canonical market stream (replaces dict + temp parquet reloads)."""

    instrument: str
    ts: pd.DatetimeIndex
    ts_sec: np.ndarray
    day_index: np.ndarray
    r: np.ndarray                # simple return * 1e4 (bp); NaN across missing native bars
    f: np.ndarray                # signed order flow; NaN when absent
    o: np.ndarray                # dOI / OI * 1e4 (bp); NaN when constant/absent
    valid: np.ndarray            # bool mask where close (or ret) row exists
    close: np.ndarray
    volume: np.ndarray
    oi: np.ndarray
    block: np.ndarray            # integer calendar-month block index
    presample: np.ndarray        # bool mask for warm-up days
    tod: np.ndarray              # active time-of-day bin (0..287)
    tod_UTC: np.ndarray
    tod_NY: np.ndarray
    tod_LON: np.ndarray
    dow: np.ndarray              # 0=Mon .. 6=Sun
    local_date: np.ndarray       # datetime64[D]
    caldays: np.ndarray | None
    bar_steps: int
    has_flow: bool
    has_ohlc: bool
    oi_varies: bool
    open: np.ndarray | None = None
    high: np.ndarray | None = None
    low: np.ndarray | None = None
    exo: dict[str, np.ndarray] = field(default_factory=dict)
    cal_cols: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    settle: np.ndarray | None = None

    def __getitem__(self, key: str):
        """Dict-style attribute access for internal helpers."""
        if key == "ts":
            return self.ts
        if key == "instrument":
            return self.instrument
        if hasattr(self, key):
            return getattr(self, key)
        if key in self.exo:
            return self.exo[key]
        if key in self.cal_cols:
            return self.cal_cols[key]
        raise KeyError(key)

    def get(self, key: str, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def with_zone(self, zone: str) -> "MarketStream":
        """Lightweight shallow view sharing arrays, swapping active ``tod`` to zone bins."""
        if zone == "UTC":
            return self
        new_tod = getattr(self, f"tod_{zone}")
        if new_tod is self.tod:
            return self
        return MarketStream(
            instrument=self.instrument, ts=self.ts, ts_sec=self.ts_sec, day_index=self.day_index,
            r=self.r, f=self.f, o=self.o, valid=self.valid, close=self.close,
            volume=self.volume, oi=self.oi, block=self.block, presample=self.presample,
            tod=new_tod, tod_UTC=self.tod_UTC, tod_NY=self.tod_NY, tod_LON=self.tod_LON,
            dow=self.dow, local_date=self.local_date, caldays=self.caldays,
            bar_steps=self.bar_steps, has_flow=self.has_flow, has_ohlc=self.has_ohlc,
            oi_varies=self.oi_varies, open=self.open, high=self.high, low=self.low,
            exo=self.exo, cal_cols=self.cal_cols, meta=self.meta, settle=self.settle,
        )


def _names(df: pd.DataFrame) -> str:
    c = [str(x) for x in df.columns]
    return ", ".join(c[:8]) + (" ..." if len(c) > 8 else "")


def _expected(ts: pd.DatetimeIndex, step: int) -> tuple[int, int]:
    """(whole trading days without a bar, bars missing on the other days).

    The normal week is learned from the table: a time of a weekday counts when it has a bar in at least half of the weeks.
    So nights, weekends and early closes of an exchange are not gaps. Exchanges move against UTC twice a year, so the zone
    with the steadiest week is used."""
    best = None
    for zone in ("UTC", ZONES["NY"], ZONES["LON"]):
        loc = ts.tz_convert(zone).tz_localize(None)
        day = (loc.normalize().as_unit("s").asi8 // 86_400).astype(np.int64)
        slot = np.zeros(ts.size, dtype=np.int64) if step >= 288 else np.asarray((loc.hour * 12 + loc.minute // 5) // step, dtype=np.int64)
        per = 1 if step >= 288 else -(-288 // step)
        first, n = int(day.min()), int(day.max() - day.min()) + 1
        have = np.zeros((n, per), dtype=bool)
        have[day - first, slot] = True
        week = (np.arange(n) + first) % 7
        want = np.zeros_like(have)
        for d in range(7):
            m = week == d
            if m.any():
                want[m] = have[m].mean(0) >= 0.5
        a, b = first, first + n - 1                                         # the table can start and end inside a day
        want[0, : slot[day == a].min()] = False
        want[-1, slot[day == b].max() + 1:] = False
        lost = want & ~have
        empty = want.any(1) & ~have.any(1)
        got = int(empty.sum()), int(lost[~empty].sum())
        if best is None or int(lost.sum()) < best[0]:
            best = int(lost.sum()), got
        if step >= 288 or not lost.any():
            break
    return best[1]


def unsplit(close: np.ndarray, ts_sec: np.ndarray, meta: dict | None) -> np.ndarray:
    """The prices on one scale, without the splits that ``prepare_frame`` took out of the returns."""
    close = np.asarray(close, dtype=float)
    for t, q in (meta or {}).get("splits", []):
        close = np.where(np.asarray(ts_sec) >= int(pd.Timestamp(t).timestamp()), close / q, close)
    return close


def coverage(work: pd.DataFrame, rows: int, repeated: int, blank: int, step: int) -> dict:
    """What the table holds and what it does not, for the window that is used."""
    ok = work["close"].notna() | work["ret"].notna()
    ts = pd.DatetimeIndex(work["ts"])[ok.to_numpy()]
    out = {"rows_read": int(rows), "repeated_times": int(repeated), "without_price": int(blank), "bars": int(ts.size)}
    if ts.size > 1 and step <= 288:
        days, bars = _expected(ts, step)
        out.update(empty_days=days, missing_bars=bars)
    return out


def prepare_frame(data, days: int | None = DEFAULT_DAYS, enforce_min_days: bool = True, splits: str = "auto") -> tuple[pd.DataFrame, dict]:
    """Validate and standardize a market table into canonical UTC columns.

    A share split is taken out of the return of its bar; the prices stay. ``splits``: "auto" takes out the sure ones,
    "drop" also the possible ones, "keep" none."""
    if splits not in ("auto", "drop", "keep"):
        raise ValueError(f"splits must be auto, drop or keep, not {splits}")
    if days is not None and int(days) < 1:
        raise ValueError(f"days must be 1 or more, not {days}")
    df, name = _read_any(data)
    notes = list(df.attrs.get("notes", []))
    if df.empty:
        raise ValueError("the table has no rows")
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_c = next((cols[k] for k in TS_NAMES if k in cols), None)
    close_c = cols.get("close")
    ret_c = cols.get("ret")
    if ts_c is None:
        raise ValueError(f"no time column; name it ts, time or date (found: {_names(df)})")
    if close_c is None and ret_c is None:
        raise ValueError(f"no price column; name it close (found: {_names(df)})")
    ts = pd.to_datetime(df[ts_c], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError(f"{int(ts.isna().sum())} times are not readable, for example {str(df[ts_c][ts.isna()].iloc[0])!r}; write them like 2024-01-31 14:05 (UTC)")
    work = pd.DataFrame({"ts": ts.to_numpy()})
    work["close"] = (
        pd.to_numeric(df[close_c], errors="coerce").astype(float).to_numpy()
        if close_c is not None else np.nan
    )
    has_ret = ret_c is not None
    if has_ret:
        work["ret"] = pd.to_numeric(df[ret_c], errors="coerce").astype(float).to_numpy()
    for key in ("flow", "volume", "oi"):
        c = cols.get(key)
        work[key] = (
            pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
            if c is not None else np.nan
        )
    for key in ("open", "high", "low"):
        c = cols.get(key)
        if c is not None:
            work[key] = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()
    for c in df.columns:
        lc = str(c).strip().lower()
        if (lc.startswith(("cal_", "x_")) or lc == "caldays") and lc not in work.columns:
            work[lc] = pd.to_numeric(df[c], errors="coerce").astype(float).to_numpy()

    if not np.isfinite(work["close"] if not has_ret else work["ret"]).any():
        raise ValueError("no usable price in the table")
    rows = len(work)
    work = work.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    repeated, blank = rows - len(work), int((work["ret"] if close_c is None else work["close"]).isna().sum())
    ts_idx = pd.DatetimeIndex(work["ts"])
    ts_idx = ts_idx.tz_convert("UTC") if ts_idx.tz is not None else ts_idx.tz_localize("UTC")
    work["ts"] = ts_idx
    if len(work) > 2:
        diffs = np.diff(to_epoch_sec(ts_idx))
        diffs = diffs[diffs > 0]
        bar_min = _spacing(diffs) / 60.0 if diffs.size else 5.0
    else:
        bar_min = 5.0
    if bar_min < 5.0 - 1e-9:
        work = _join(work)
        ts_idx = pd.DatetimeIndex(work["ts"])
        notes.append(f"{f'{bar_min:g}-minute' if bar_min >= 1 else f'{60 * bar_min:g}-second'} bars are joined to 5-minute bars")
        gaps = np.diff(to_epoch_sec(ts_idx))
        bar_min = _spacing(gaps) / 60.0 if gaps.size else 5.0
    if abs(bar_min / 5.0 - round(bar_min / 5.0)) > 1e-6:
        raise ValueError(f"bars are {bar_min:g} minutes apart; use a multiple of 5 minutes")
    off = (ts_idx.second != 0) | (ts_idx.minute % 5 != 0)
    if off.sum() == 1 and off[-1] and len(work) > 2:      # downloads often end with the price of this moment
        notes.append(f"the last row, {str(ts_idx[-1])[:19]}, is not a finished bar and is left out")
        work, ts_idx, off = work.iloc[:-1].copy(), ts_idx[:-1], off[:-1]
    if off.any():                                       # for example closing times such as 14:04:59
        low = ts_idx.floor("5min")
        if not low.is_unique:
            raise ValueError(f"{int(off.sum())} times are not on a 5-minute mark, for example {ts_idx[off][0]}; use the start time of each bar")
        notes.append(f"{int(off.sum())} times such as {str(ts_idx[off][0])[:19]} are moved down to the 5-minute mark")
        ts_idx = low
        work["ts"] = ts_idx
    taken = []
    if not has_ret:
        work["ret"] = work["close"].pct_change(fill_method=None)
        if splits != "keep":
            for t, q, sure in df.attrs.get("splits", []):
                if sure or splits == "drop":                                                     # the rest of the move is real
                    at = np.asarray(ts_idx == pd.to_datetime(t, utc=True).floor("5min"))           # bars may have been joined
                    work.loc[at, "ret"] = (1.0 + work.loc[at, "ret"]) / q - 1.0
                    taken.append([str(pd.to_datetime(t, utc=True).floor("5min")), float(q)])
        if splits == "keep":
            notes = [x.replace(LEFT_OUT, "It is kept, as asked") for x in notes]
        elif splits == "drop":
            notes = [x.replace(KEPT, LEFT_OUT) if "maybe a split" in x else x for x in notes]

    if days is not None:
        last_day = ts_idx.max().normalize()
        start = last_day - pd.Timedelta(days=int(days) - 1)
        if int(days) == DEFAULT_DAYS and ts_idx.min() < start - pd.Timedelta(days=1):
            notes.append(f"the table starts on {ts_idx.min().date()}; the last {int(days)} days are used, --days N uses more")
        work = work.loc[work["ts"] >= start].reset_index(drop=True)
        ts_idx = pd.DatetimeIndex(work["ts"])

    n_days = int(day_index_from_ts(ts_idx).size and np.unique(day_index_from_ts(ts_idx)).size)
    if enforce_min_days and n_days < MIN_DAYS:
        cut = f" in the last {int(days)} days" if days is not None and int(days) < MIN_DAYS else ""
        raise ValueError(f"only {n_days} day{'s' if n_days != 1 else ''} of data{cut}; at least {MIN_DAYS} are needed")
    base = ["ts", "close", "ret", "flow", "volume", "oi"]
    work = work[base + [c for c in work.columns if c not in base]]
    meta = {
        "world": name,
        "start": str(work["ts"].min()),
        "end": str(work["ts"].max()),
        "n_bars": int(len(work)),
        "bar_minutes": round(bar_min, 3),
        "days": int(days) if days is not None else n_days,
        "notes": notes,
    }
    if taken:
        meta["splits"] = taken
    meta["coverage"] = coverage(work, df.attrs.get("rows", rows), repeated, blank, infer_bar_steps(ts_idx))
    return work, meta


def _usual_count(ts: pd.DatetimeIndex, last_day: pd.Timestamp) -> bool:
    """True when the last day holds as many bars as a usual day (the clocks of an exchange move against UTC)."""
    old = ts[ts < last_day]
    n = pd.Series(1, index=old.normalize()).groupby(level=0).size().iloc[-20:]
    return bool(len(n)) and int((ts >= last_day).sum()) >= float(n.median())


def _usual_last_bar(ts: pd.DatetimeIndex, last_day: pd.Timestamp) -> pd.Timedelta:
    """Time of day of the last bar on a normal day: the median of the 20 days before the last one. The last day of a
    table is complete when it reaches this bar (23:55 for 5-minute bars around the clock, 23:00 for hourly bars)."""
    old = ts[ts < last_day]
    if not len(old):
        return pd.Timedelta(hours=23, minutes=55)
    day = old.normalize()
    end = pd.Series(old - day).groupby(np.asarray(day.asi8)).max().iloc[-20:]
    return end.sort_values().iloc[len(end) // 2]


def build_stream(
    data,
    days: int | None = DEFAULT_DAYS,
    presample_days: int = PRESAMPLE_DAYS,
    enforce_min_days: bool = True,
    keep_incomplete_last_day: bool = False,
) -> MarketStream:
    """Build an in-memory ``MarketStream`` on a canonical grid (NO temp parquet files).

    For coarse bars (>= 1 day, i.e., bar_steps >= 288), operates directly on the native bar index
    instead of exploding 10 years of daily bars into 1,000,000 empty 5-minute slots!
    """
    frame, meta = prepare_frame(data, days=days, enforce_min_days=enforce_min_days)
    ts = pd.DatetimeIndex(frame["ts"])
    ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
    step = infer_bar_steps(ts)

    # For daily or coarser bars (bar_steps >= 288), use the native timestamps directly.
    if step >= 288:
        grid = ts
        b = frame.set_index(ts)
        has_close = b["close"].notna().to_numpy()
        has_ret = b["ret"].notna().to_numpy()
        valid = has_close | has_ret
        ts_sec = to_epoch_sec(grid)
        d_idx = ts_sec // 86_400
        # On daily data, consecutive observations within <= 5 calendar days (handles weekends/holidays)
        prev = np.r_[False, (np.diff(d_idx) <= 5) & valid[:-1]] & valid
        r = np.where(valid & (prev | (np.arange(grid.size) > 0)), 1e4 * b["ret"].to_numpy(float), np.nan)
        r = np.where(np.isfinite(r), r, np.nan)
        presample = np.arange(grid.size) < min(max(10, presample_days), max(10, grid.size // 6))
    else:
        d0, d1 = ts.min().normalize(), ts.max().normalize()
        if not keep_incomplete_last_day and ts.max() < d1 + _usual_last_bar(ts, d1) and not _usual_count(ts, d1):
            # Only drop incomplete last day when at least 1 complete day remains
            if d1 > d0:
                d1 = d1 - pd.Timedelta(days=1)
        grid = pd.date_range(d0, d1 + pd.Timedelta(hours=23, minutes=55), freq="5min", tz="UTC")
        b = frame.set_index(ts).reindex(grid)
        has_close = b["close"].notna().to_numpy()
        has_ret = b["ret"].notna().to_numpy()
        valid = has_close | has_ret
        if step == 1:
            prev = np.r_[False, valid[:-1]]
        else:
            iv = np.where(valid, np.arange(valid.size), -1)
            last = np.maximum.accumulate(np.r_[-1, iv[:-1]])
            prev = valid & (last >= 0) & (np.arange(valid.size) - last == step)
        r = np.where(valid & prev, 1e4 * b["ret"].to_numpy(float), np.nan)
        presample = np.asarray(grid < d0 + pd.Timedelta(days=presample_days))
        ts_sec = to_epoch_sec(grid)
        d_idx = ts_sec // 86_400

    f = np.where(valid, b["flow"].to_numpy(float), np.nan)
    f_fin = f[np.isfinite(f)]
    has_flow = bool(f_fin.size > 1 and float(np.nanstd(f_fin)) > 0.0)
    oi = b["oi"].to_numpy(float)
    oi_fin = oi[np.isfinite(oi)]
    oi_var = bool(oi_fin.size > 1 and np.nanstd(oi_fin) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if step > 1 and step < 288:
            oprev = pd.Series(oi).ffill().shift(1).to_numpy()
        else:
            oprev = np.r_[np.nan, oi[:-1]]
        o = np.where(valid & prev & oi_var, 1e4 * (oi - oprev) / oprev, np.nan)

    month = (grid.year - grid.year[0]) * 12 + grid.month
    tod_utc = np.asarray(grid.hour * 12 + grid.minute // 5, dtype=np.int64)
    tod_ny = _local_tod(grid, ZONES["NY"])
    tod_lon = _local_tod(grid, ZONES["LON"])

    open_arr = b["open"].to_numpy(float) if "open" in b.columns else None
    high_arr = b["high"].to_numpy(float) if "high" in b.columns else None
    low_arr = b["low"].to_numpy(float) if "low" in b.columns else None
    has_ohlc = bool(
        high_arr is not None and low_arr is not None
        and np.isfinite(high_arr).any() and np.isfinite(low_arr).any()
    )

    exo = {c: b[c].to_numpy(float) for c in b.columns if str(c).startswith("x_")}
    cal_cols = {c: b[c].to_numpy(float) for c in b.columns if str(c).startswith("cal_")}
    caldays = b["caldays"].to_numpy(float) if "caldays" in b.columns else None

    return MarketStream(
        instrument=meta["world"],
        ts=grid,
        ts_sec=ts_sec,
        day_index=d_idx,
        r=r.astype(np.float64),
        f=f.astype(np.float64),
        o=o.astype(np.float64),
        valid=valid.astype(bool),
        close=b["close"].to_numpy(float),
        volume=b["volume"].to_numpy(float),
        oi=oi.astype(float),
        block=np.asarray(month, dtype=np.int64),
        presample=np.asarray(presample, dtype=bool),
        tod=tod_utc,
        tod_UTC=tod_utc,
        tod_NY=tod_ny,
        tod_LON=tod_lon,
        dow=np.asarray(grid.day_of_week, dtype=np.int64),
        local_date=np.asarray(grid.normalize().tz_localize(None).values.astype("datetime64[D]")),
        caldays=caldays,
        bar_steps=step,
        has_flow=has_flow,
        has_ohlc=has_ohlc,
        oi_varies=oi_var,
        open=open_arr,
        high=high_arr,
        low=low_arr,
        exo=exo,
        cal_cols=cal_cols,
        meta=meta,
        settle=np.zeros(grid.size, dtype=bool),
    )

"""Pandas 2 & 3 proof in-memory market stream representation.

All timestamp arithmetic uses explicit UTC epoch seconds (int64), immune to pandas 2 (ns) vs
pandas 3 (us) internal datetime resolution differences. Zero temporary parquet round-trips.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pathlib

import numpy as np
import pandas as pd

from .config import DEFAULT_DAYS, MIN_DAYS, PRESAMPLE_DAYS

ZONES = {"NY": "America/New_York", "LON": "Europe/London"}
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
    return max(1, int(round(float(np.median(diffs)) / float(BASE_STEP_SEC))))


def _local_tod(grid: pd.DatetimeIndex, tz: str) -> np.ndarray:
    loc = grid.tz_convert(tz)
    return np.asarray(loc.hour * 12 + loc.minute // 5, dtype=np.int64)


def _read_any(data) -> tuple[pd.DataFrame, str]:
    if isinstance(data, pd.DataFrame):
        return data.copy(), "data"
    path = pathlib.Path(data)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path), path.stem
    if suffix in (".csv", ".tsv", ".txt"):
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep), path.stem
    raise ValueError(f"unsupported data file type: {suffix} (use .parquet or .csv)")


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


def prepare_frame(data, days: int | None = DEFAULT_DAYS, enforce_min_days: bool = True) -> tuple[pd.DataFrame, dict]:
    """Validate and standardize a market table into canonical UTC columns."""
    df, name = _read_any(data)
    if df.empty:
        raise ValueError("data is empty")
    cols = {str(c).strip().lower(): c for c in df.columns}
    ts_c = next((cols[k] for k in TS_NAMES if k in cols), None)
    close_c = cols.get("close")
    ret_c = cols.get("ret")
    if ts_c is None:
        raise ValueError("data needs a timestamp column: ts (or timestamp/time/datetime/date)")
    if close_c is None and ret_c is None:
        raise ValueError("data needs a close column (or a ret column)")
    ts = pd.to_datetime(df[ts_c], utc=True, errors="coerce")
    if ts.isna().any():
        raise ValueError("timestamps contain missing or unreadable values; expected UTC timestamps")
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

    work = work.sort_values("ts").drop_duplicates("ts", keep="last").reset_index(drop=True)
    ts_idx = pd.DatetimeIndex(work["ts"])
    ts_idx = ts_idx.tz_convert("UTC") if ts_idx.tz is not None else ts_idx.tz_localize("UTC")
    work["ts"] = ts_idx
    if len(work) > 2:
        diffs = np.diff(to_epoch_sec(ts_idx))
        diffs = diffs[diffs > 0]
        bar_min = float(np.median(diffs)) / 60.0 if diffs.size else 5.0
    else:
        bar_min = 5.0
    if bar_min < 5.0 - 1e-9:
        raise ValueError(
            f"bars are {bar_min:g} minutes apart; the engine needs 5-minute bars or coarser "
            "(resample first, e.g. df.resample('5min', on='ts').agg(...))"
        )
    if abs(bar_min / 5.0 - round(bar_min / 5.0)) > 1e-6:
        raise ValueError(f"bar spacing {bar_min:g} minutes is not a multiple of 5 minutes")
    off = (ts_idx.second != 0) | (ts_idx.minute % 5 != 0)
    if off.any():
        raise ValueError(
            f"{int(off.sum())} timestamps are not on a 5-minute mark (e.g. {ts_idx[off][0]}); "
            "use bar start times on :00, :05, ... (floor them with ts.dt.floor('5min'))"
        )
    if not has_ret:
        work["ret"] = work["close"].pct_change(fill_method=None)

    if days is not None:
        last_day = ts_idx.max().normalize()
        start = last_day - pd.Timedelta(days=int(days) - 1)
        work = work.loc[work["ts"] >= start].reset_index(drop=True)
        ts_idx = pd.DatetimeIndex(work["ts"])

    n_days = int(day_index_from_ts(ts_idx).size and np.unique(day_index_from_ts(ts_idx)).size)
    if enforce_min_days and n_days < MIN_DAYS:
        raise ValueError(
            f"only {n_days} days of data in the window; the engine needs at least {MIN_DAYS} days "
            "(use more history or a larger days=)"
        )
    base = ["ts", "close", "ret", "flow", "volume", "oi"]
    work = work[base + [c for c in work.columns if c not in base]]
    meta = {
        "world": name,
        "start": str(work["ts"].min()),
        "end": str(work["ts"].max()),
        "n_bars": int(len(work)),
        "bar_minutes": round(bar_min, 3),
        "days": int(days) if days is not None else n_days,
    }
    return work, meta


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
        if not keep_incomplete_last_day and ts.max() < d1 + pd.Timedelta(hours=23, minutes=55):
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
        dow=np.asarray(grid.dayofweek, dtype=np.int64),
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

"""Data loading for benchmark world files. Read-only access to world parquet files.

World schema:
  ts, close, ret, flow, volume, oi — 5-minute bars, UTC.
Adds calendar features + monthly prequential blocks.
"""
import numpy as np
import pandas as pd

BAR_MIN = 5
BINS_PER_DAY = 288  # 24*60/5


def load_world(path: str, max_days: int | None = None) -> pd.DataFrame:
    """Load one world parquet, sorted by ts, with feature columns added.

    max_days: keep only the first `max_days` calendar days (for tiny smoke tests).
    Never modifies the source file.
    """
    df = pd.read_parquet(path)
    df = df.sort_values("ts").reset_index(drop=True)
    ts = pd.to_datetime(df["ts"], utc=True)
    df["ts"] = ts
    df["tod"] = (ts.dt.hour * 12 + ts.dt.minute // 5).astype(np.int64)  # 0..287
    df["dow"] = ts.dt.dayofweek.astype(np.int64)  # 0=Mon
    df["date"] = ts.dt.date
    # Monthly prequential blocks: fit on past months only, refit at each month start.
    df["block"] = ts.dt.strftime("%Y-%m")
    # Safe transforms (NaN-free: fill with 0/median).
    df["logvol"] = np.log1p(df["volume"].clip(lower=0).fillna(0))
    oi = df["oi"].replace([np.inf, -np.inf], np.nan)
    doi = oi.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["d_oi"] = doi.clip(-1, 1)
    df["ret_f"] = df["ret"].fillna(0.0).astype(float)
    df["flow_f"] = df["flow"].fillna(0.0).astype(float)
    if max_days is not None:
        days = sorted(df["date"].unique())[:max_days]
        mask = df["date"].isin(days)
        df = pd.DataFrame(df.loc[mask]).reset_index(drop=True)
    return pd.DataFrame(df)

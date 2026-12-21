"""Synthetic market generator backed by asymmetric two-component volatility and empirical-Bayes seasonality.

Uses the exact same analytical-gradient B2C_ASYM volatility model as the forecasting engine
(two-component centered asymmetric Beta-t-GARCH: slow rho + fast phi + leverage gamma_q/gamma_s
+ Student-t tails) with pandas-2/3-safe epoch-second slot extraction and dmult=1 (avoids the
v1 Saturday-multiplier outlier bug). Supports ``plant=(bars, drift_sd)`` for controlled benchmarks.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..stream import to_epoch_sec
from . import garch_fast, student_t


def _slots_safe(ts_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, int]:
    """Pandas-2/3-proof slot index and day type (0=weekday, 1=Sat, 2=Sun)."""
    ts = pd.DatetimeIndex(pd.to_datetime(ts_index, utc=True))
    sec = to_epoch_sec(ts)
    diffs = np.diff(sec)
    diffs = diffs[diffs > 0]
    step_min = max(1, int(round(float(np.median(diffs)) / 60.0))) if diffs.size else 5
    if step_min >= 1440:
        return np.zeros(len(ts), dtype=np.int64), np.asarray(
            np.where(ts.dayofweek == 5, 1, np.where(ts.dayofweek == 6, 2, 0)), dtype=np.int64
        ), step_min
    nslot = max(1, 1440 // step_min)
    sl = np.minimum(((ts.hour * 60 + ts.minute) // step_min).to_numpy(dtype=np.int64), nslot - 1)
    dt = np.asarray(np.where(ts.dayofweek == 5, 1, np.where(ts.dayofweek == 6, 2, 0)), dtype=np.int64)
    return sl, dt, step_min


def _ar_feats(u: np.ndarray) -> np.ndarray:
    n = u.size
    X = np.zeros((n, 4), dtype=np.float64)
    for j, L in enumerate((1, 2, 3)):
        if L < n:
            X[L:, j] = u[:-L]
    cs = np.r_[0.0, np.cumsum(u)]
    t = np.arange(n)
    a = np.maximum(t - 12, 0)
    X[:, 3] = (cs[t] - cs[a]) / np.maximum(t - a, 1)
    return X


class MTEGenV3:
    """B2C_ASYM generative twin of the Market Theory Engine v1.3."""

    def __init__(self, harmonics: int = 4, raw_dense_bins: bool = False):
        self.harmonics = int(harmonics)
        self.raw_dense_bins = bool(raw_dense_bins)
        self.vol: dict = {}
        self.coef: np.ndarray = np.zeros(5, dtype=np.float64)
        self.prof: np.ndarray = np.ones(1, dtype=np.float64)
        self.step: int = 5
        self.nslot: int = 288
        self.has_vol: bool = False
        self.vol_model: dict = {}
        self.start_close: float = 100.0
        self.c_nu_val: float = 1.0
        self.e_scale_clip: float = 12.0

    def fit(self, df: pd.DataFrame) -> "MTEGenV3":
        ts = pd.DatetimeIndex(pd.to_datetime(df["ts"], utc=True))
        close = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
        lc = np.log(np.maximum(close, 1e-12))
        r = np.r_[0.0, np.diff(lc)] * 1e4  # bp
        r = np.where(np.isfinite(r), r, 0.0)
        self.start_close = float(close[0]) if np.isfinite(close[0]) and close[0] > 0 else 100.0

        sl, _dt, step = _slots_safe(ts)
        self.step = step
        self.nslot = 1 if step >= 1440 else max(1, 1440 // step)

        a = np.abs(r - np.median(r))
        if self.nslot <= 1:
            prof = np.ones(1, dtype=np.float64) * max(float(np.mean(a)), 1e-6)
        else:
            # Map native slots into 288-bin grid or shrink directly on nslot
            cnt = np.bincount(sl, minlength=self.nslot).astype(np.float64)
            s1 = np.bincount(sl, weights=a, minlength=self.nslot)
            s2 = np.bincount(sl, weights=a * a, minlength=self.nslot)
            m = np.where(cnt > 0, s1 / np.maximum(cnt, 1.0), np.nan)
            gmean = float(np.nanmean(m)) if np.isfinite(m).any() else 1.0
            m0 = np.where(np.isfinite(m), m, gmean)
            ok = cnt > 1
            if ok.sum() > 2 * self.harmonics + 1:
                k = np.arange(self.nslot, dtype=np.float64) * 2.0 * math.pi / self.nslot
                X = np.column_stack(
                    [np.ones(self.nslot)]
                    + [fn(h * k) for h in range(1, self.harmonics + 1) for fn in (np.cos, np.sin)]
                )
                sw = np.sqrt(cnt[ok])
                beta = np.linalg.lstsq(X[ok] * sw[:, None], m0[ok] * sw, rcond=None)[0]
                sm = X @ beta
                within = np.where(ok, (s2 - cnt * m0 * m0) / np.maximum(cnt - 1.0, 1.0), 0.0)
                pooled = float(np.sum(within[ok] * (cnt[ok] - 1.0)) / max(np.sum(cnt[ok] - 1.0), 1.0))
                noise = pooled / np.maximum(cnt, 1.0)
                tau2 = max(0.0, float(np.sum((cnt * ((m0 - sm) ** 2 - noise))[ok]) / max(np.sum(cnt[ok]), 1.0)))
                lam = np.where(ok, tau2 / np.maximum(tau2 + noise, 1e-18), 0.0)
                if self.raw_dense_bins and self.nslot <= 24:
                    # Preserve sharp hourly equity open/close spikes for densely sampled bins
                    prof = np.where(cnt >= 30.0, m0, np.where(ok, sm + lam * (m0 - sm), sm))
                else:
                    prof = np.where(ok, sm + lam * (m0 - sm), sm)
            else:
                prof = m0
            prof = np.maximum(prof, 0.15 * max(gmean, 1e-6))
            prof = prof * (float(np.sum(cnt)) / max(float(np.sum(prof * cnt)), 1e-12))

        self.prof = prof
        sv = prof[sl]
        u = r / np.maximum(sv, 1e-9)
        X = _ar_feats(u)
        D = np.column_stack([np.ones(u.size), X])
        self.coef = np.linalg.lstsq(D, u, rcond=None)[0]
        e = u - D @ self.coef
        e = e - np.median(e)
        e_fit = np.ascontiguousarray(e[1:], dtype=np.float64)
        self.vol = garch_fast.fit_b2c_fast(e_fit, x_exo=None, start=None)
        self.c_nu_val, _ = student_t.c_nu_and_grad(self.vol["nu"], student_t._GL_U, student_t._GL_WT)
        # Keep mild tail sanity bound for finite-sample simulation moments (never clips typical moves)
        self.e_scale_clip = max(12.0, float(np.quantile(np.abs(e_fit), 0.999) / (np.std(e_fit) + 1e-9) * 1.5))

        self.has_vol = "volume" in df.columns and bool(np.nanmax(pd.to_numeric(df["volume"], errors="coerce").to_numpy(float)) > 0)
        if self.has_vol:
            vol = np.maximum(pd.to_numeric(df["volume"], errors="coerce").to_numpy(float), 0.0)
            lv = np.log1p(vol)
            g_lv = float(np.nanmean(lv))
            mprof = np.array([
                float(np.nanmean(lv[sl == k])) if np.any(sl == k) else g_lv for k in range(self.nslot)
            ], dtype=np.float64)
            dev = lv - mprof[sl]
            z = np.abs(e) / (float(np.std(e)) + 1e-12)
            Xv = np.column_stack([np.ones(r.size - 1), dev[:-1], z[1:]])
            cv = np.linalg.lstsq(Xv, dev[1:], rcond=None)[0]
            self.vol_model = {"prof": mprof, "coef": cv, "sd": float(np.std(dev[1:] - Xv @ cv))}
        return self

    def simulate(
        self,
        ts: pd.DatetimeIndex | pd.Series,
        seed: int,
        plant: tuple[np.ndarray, np.ndarray | float] | None = None,
        anchor_close: float | None = None,
        burn: int = 200,
    ) -> pd.DataFrame:
        """Simulate a strictly sequential OHLCV path from the fitted B2C_ASYM model."""
        rng = np.random.default_rng(int(seed))
        ts_idx = pd.DatetimeIndex(pd.to_datetime(ts, utc=True))
        sl, _dt, _ = _slots_safe(ts_idx)
        sl = np.minimum(sl, self.nslot - 1)
        n = len(ts_idx)
        p = self.vol
        nu = float(p["nu"])
        om_q = float(p["omega_q"])
        rho = float(p["rho"])
        phi = float(p["phi"])
        aq = float(p["alpha_q"])
        a_s = float(p["alpha_s"])
        gq = float(p["gamma_q"])
        gs = float(p["gamma_s"])
        h0 = float(p["h0"])
        c_nu = float(self.c_nu_val)
        h_min = 1e-4 * max(h0, 1e-12)
        h_max = 100.0 * max(h0, 1e-12)

        # Draw Student-t innovations (scale-1 matches B2C_ASYM likelihood exactly)
        n_tot = n + max(0, int(burn))
        t_draws = np.clip(rng.standard_t(nu, size=n_tot), -self.e_scale_clip, self.e_scale_clip)
        q = max(om_q, h_min)
        s = 0.0
        h = max(q + s, h_min)
        for t in range(int(burn)):
            d = math.sqrt(h) * t_draws[t]
            d2 = d * d
            u_sc = d2 / h
            s_raw = (nu + 1.0) * d2 / (nu - 2.0 + u_sc)
            xi = s_raw - c_nu * h
            ell = 0.5 * s_raw if d < 0.0 else (-0.5 * s_raw if d > 0.0 else 0.0)
            q = max(om_q + rho * (q - om_q) + aq * xi + gq * ell, h_min)
            s = phi * s + a_s * xi + gs * ell
            h = min(h_max, max(q + s, h_min))
            s = h - q

        drift = np.zeros(n, dtype=np.float64)
        if plant is not None:
            drift[plant[0]] += plant[1]

        sv = self.prof[sl]
        u = np.zeros(n, dtype=np.float64)
        hh = np.empty(n, dtype=np.float64)
        c0, c1, c2, c3, c4 = (float(v) for v in self.coef)
        roll_sum = 0.0
        for t in range(n):
            d = math.sqrt(h) * t_draws[burn + t]
            u1 = u[t - 1] if t >= 1 else 0.0
            u2 = u[t - 2] if t >= 2 else 0.0
            u3 = u[t - 3] if t >= 3 else 0.0
            rm = (roll_sum / min(t, 12)) if t > 0 else 0.0
            loc = c0 + c1 * u1 + c2 * u2 + c3 * u3 + c4 * rm
            ut = loc + d + drift[t] * math.sqrt(h)
            u[t] = ut
            hh[t] = h
            roll_sum += ut
            if t >= 12:
                roll_sum -= u[t - 12]
            # Update two-component asymmetric score-driven variance
            d2 = d * d
            u_sc = d2 / h
            s_raw = (nu + 1.0) * d2 / (nu - 2.0 + u_sc)
            xi = s_raw - c_nu * h
            ell = 0.5 * s_raw if d < 0.0 else (-0.5 * s_raw if d > 0.0 else 0.0)
            q = max(om_q + rho * (q - om_q) + aq * xi + gq * ell, h_min)
            s = phi * s + a_s * xi + gs * ell
            h = min(h_max, max(q + s, h_min))
            s = h - q

        r = u * sv / 1e4
        p0 = float(self.start_close if anchor_close is None else anchor_close)
        close = p0 * np.exp(np.cumsum(r))
        sd_e = math.sqrt(nu / (nu - 2.0)) if nu > 2.0 else 1.0
        bsd = sv * np.sqrt(hh) * sd_e / 1e4
        W = np.cumsum(rng.standard_normal((n, 12)) * (bsd / math.sqrt(12.0))[:, None], axis=1)
        k = (np.arange(1, 13, dtype=np.float64) / 12.0)[None, :]
        path = W - k * W[:, -1:] + k * r[:, None]
        openp = np.r_[p0, close[:-1]]
        hi = np.maximum(openp * np.exp(np.maximum(path.max(axis=1), 0.0)), np.maximum(openp, close))
        lo = np.minimum(openp * np.exp(np.minimum(path.min(axis=1), 0.0)), np.minimum(openp, close))
        out = pd.DataFrame({
            "ts": ts_idx.to_numpy(),
            "open": openp,
            "high": hi,
            "low": lo,
            "close": close,
            "ret": r,
        })
        if self.has_vol:
            vm = self.vol_model
            zabs = np.abs(u - np.median(u)) / (float(np.std(u)) + 1e-12)
            dev = np.zeros(n, dtype=np.float64)
            eps = rng.standard_normal(n) * vm["sd"]
            vc0, vc1, vc2 = (float(x) for x in vm["coef"])
            for t in range(1, n):
                dev[t] = vc0 + vc1 * dev[t - 1] + vc2 * zabs[t] + eps[t]
            out["volume"] = np.clip(np.expm1(vm["prof"][sl] + dev), 0.0, None)
        return out

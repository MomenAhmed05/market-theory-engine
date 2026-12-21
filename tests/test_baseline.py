"""Mathematical correctness, analytical gradients, MC multi-step check, and strict causality."""
from __future__ import annotations

import numpy as np
import pandas as pd

from market_theory_engine import api
from market_theory_engine.baseline import garch_fast, student_t
from market_theory_engine.config import EngineConfig


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))))


def test_digamma_accuracy():
    from scipy.special import digamma
    for x in (0.5, 1.0, 1.25, 2.5, 4.0, 7.99, 8.0, 25.0, 100.0):
        assert abs(student_t.digamma_njit(x) - float(digamma(x))) < 1e-12


def test_c_nu_and_grad_accuracy():
    from scipy import integrate, stats
    eps = 1e-5
    for nu in (2.8, 4.0, 5.0, 8.5, 20.0, 60.0):
        ref, _ = integrate.quad(
            lambda z: (nu + 1.0) * z * z / (nu - 2.0 + z * z) * stats.t.pdf(z, nu),
            -np.inf, np.inf, epsabs=1e-10, epsrel=1e-10,
        )
        val, dval = student_t.c_nu_and_grad(nu, student_t._GL_U, student_t._GL_WT)
        assert abs(val - ref) < 1e-6, f"nu={nu}: {val} vs {ref}"
        vp, _ = student_t.c_nu_and_grad(nu + eps, student_t._GL_U, student_t._GL_WT)
        vm, _ = student_t.c_nu_and_grad(nu - eps, student_t._GL_U, student_t._GL_WT)
        fd = (vp - vm) / (2.0 * eps)
        assert abs(dval - fd) / max(1.0, abs(fd)) < 1e-5, f"nu={nu}: grad {dval} vs fd {fd}"


def test_garch_t_analytical_gradient():
    rng = np.random.default_rng(1)
    e = rng.standard_t(5, size=1500)
    h0 = float(np.var(e))
    theta = np.array([0.02, 0.05, 0.08, 0.85, 5.2], dtype=np.float64)
    _, grad = garch_fast.garch_t_negll_grad(e, *theta, h0)
    fd = np.zeros_like(grad)
    eps = 1e-6
    for i in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        fp, _ = garch_fast.garch_t_negll_grad(e, *tp, h0)
        fm, _ = garch_fast.garch_t_negll_grad(e, *tm, h0)
        fd[i] = (fp - fm) / (2.0 * eps)
    assert _rel_err(grad, fd) < 1e-5, f"GARCH-t grad {grad} vs fd {fd}"


def test_tgas_analytical_gradient():
    rng = np.random.default_rng(2)
    e = rng.standard_t(5, size=1500)
    h0 = float(np.var(e))
    theta = np.array([0.02, 0.04, 0.07, 0.88, 4.8], dtype=np.float64)
    _, grad = garch_fast.tgas_negll_grad(e, *theta, h0)
    fd = np.zeros_like(grad)
    eps = 1e-6
    for i in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        fp, _ = garch_fast.tgas_negll_grad(e, *tp, h0)
        fm, _ = garch_fast.tgas_negll_grad(e, *tm, h0)
        fd[i] = (fp - fm) / (2.0 * eps)
    assert _rel_err(grad, fd) < 1e-5, f"TGAS grad {grad} vs fd {fd}"


def test_b2c_analytical_gradient():
    rng = np.random.default_rng(3)
    e = rng.standard_t(6, size=1500)
    # Keep away from exact 0 where indicator changes sign (standard practice)
    e = np.where(np.abs(e) < 1e-3, 0.05, e)
    x_exo = rng.normal(0.0, 1.0, size=1500)
    h0 = float(np.var(e))
    # [mu, omega_q, rho, phi, alpha_q, alpha_s, gamma_q, gamma_s, delta_x, nu]
    theta = np.array([0.01, 1.2 * h0, 0.985, 0.78, 0.025, 0.045, 0.03, 0.06, 0.05 * h0, 5.5], dtype=np.float64)
    _, grad = garch_fast.b2c_negll_grad(e, x_exo, *theta, h0, student_t._GL_U, student_t._GL_WT, True)
    fd = np.zeros_like(grad)
    eps = 1e-6
    for i in range(theta.size):
        tp, tm = theta.copy(), theta.copy()
        tp[i] += eps
        tm[i] -= eps
        fp, _ = garch_fast.b2c_negll_grad(e, x_exo, *tp, h0, student_t._GL_U, student_t._GL_WT, True)
        fm, _ = garch_fast.b2c_negll_grad(e, x_exo, *tm, h0, student_t._GL_U, student_t._GL_WT, True)
        fd[i] = (fp - fm) / (2.0 * eps)
    assert _rel_err(grad, fd) < 1e-5, f"B2C grad {grad} vs fd {fd}"


def test_b2c_closed_form_multistep_matches_mc():
    """Verify exact closed-form E[h_{t+k} | F_t] against 200,000 Monte Carlo paths."""
    rng = np.random.default_rng(123)
    nu = 6.0
    om_q, rho, phi = 1.0, 0.98, 0.75
    aq, a_s, gq, gs = 0.02, 0.05, 0.03, 0.06
    c_val = student_t.c_nu(nu)
    H = 60
    N = 200_000
    q = np.full(N, 1.8)
    s = np.full(N, 0.9)
    mc_means = np.empty(H)
    for k in range(1, H + 1):
        h = np.maximum(q + s, 1e-4)
        mc_means[k - 1] = float(np.mean(h))
        z = rng.standard_t(nu, size=N)
        d = np.sqrt(h) * z
        d2 = d * d
        u = z * z
        s_raw = (nu + 1.0) * d2 / (nu - 2.0 + u)
        xi = s_raw - c_val * h
        ell = np.where(d < 0.0, 0.5 * s_raw, -0.5 * s_raw)
        q = np.maximum(om_q + rho * (q - om_q) + aq * xi + gq * ell, 1e-4)
        s = phi * s + a_s * xi + gs * ell
    ks = np.arange(0, H, dtype=np.float64)
    closed = om_q + (rho ** ks) * (1.8 - om_q) + (phi ** ks) * 0.9
    max_rel = float(np.max(np.abs(mc_means - closed) / closed))
    assert max_rel < 0.015, f"MC vs closed-form max rel error {max_rel:.4f}"


def test_future_perturbation_invariance():
    """Bit-exact causality test: corrupting bars >= T_cut must NOT change forecasts < T_cut."""
    n = 90 * 288
    ts = pd.date_range("2023-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(99)
    ret = rng.standard_t(5, size=n) * 0.001
    flow = rng.normal(0.0, 0.2, size=n)
    close = 100.0 * np.exp(np.cumsum(ret))
    df1 = pd.DataFrame({"ts": ts, "close": close, "ret": ret, "flow": flow})
    df2 = df1.copy()
    # Corrupt the last 20 days massively (returns, flow, close)
    cut_ts = ts[-20 * 288]
    cut_block_start = pd.Timestamp("2023-03-01", tz="UTC")  # block boundary strictly before corruption
    df2.loc[df2["ts"] >= cut_ts, "ret"] = 0.25
    df2.loc[df2["ts"] >= cut_ts, "flow"] = -0.99
    df2.loc[df2["ts"] >= cut_ts, "close"] = 9999.0
    # Fix member explicitly so member-selection itself is invariant up to the cut block
    cfg1 = EngineConfig(bstar_members=("B2C",), bstar_zones=("UTC",), var_mode="eb_winsor")
    fc1 = api.forecast(df1, days=120, horizons=(12,), config=cfg1)
    fc2 = api.forecast(df2, days=120, horizons=(12,), config=cfg1)
    m = (fc1["ts"] < cut_block_start).to_numpy()
    assert m.sum() > 1000
    for col in ("mu_bp", "sigma_bp", "dof", "var_bp2", "var_12_bp2"):
        a = fc1.loc[m, col].to_numpy()
        b = fc2.loc[m, col].to_numpy()
        assert np.array_equal(a, b), f"causality violation in {col}: max diff {np.max(np.abs(a - b))}"


def test_strict_forecast_causality_same_bar_flow():
    """Mutating flow[t0] or ANY column strictly after t0 must give 0.0 exact diff at t0."""
    n = 90 * 288
    ts = pd.date_range("2023-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(77)
    ret = rng.standard_t(5, size=n) * 0.001
    # Strong contemporaneous correlation (like real crypto perps & US hourly tick-rule flow)
    flow = 0.8 * (ret / (np.std(ret) + 1e-12)) + rng.normal(0.0, 0.3, size=n)
    close = 100.0 * np.exp(np.cumsum(ret))
    open_p = np.r_[100.0, close[:-1]]
    high_p = np.maximum(open_p, close) * 1.0005
    low_p = np.minimum(open_p, close) * 0.9995
    vol = rng.lognormal(8.0, 0.5, size=n)
    oi = 1e6 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n)))
    df1 = pd.DataFrame({
        "ts": ts, "open": open_p, "high": high_p, "low": low_p, "close": close,
        "ret": ret, "flow": flow, "volume": vol, "oi": oi,
    })
    # Pick t0 inside the scored region (mid-February, block 1 -> fitted on January only)
    t0_idx = 45 * 288 + 100
    t0_ts = ts[t0_idx]

    # Even if a caller passes causal_return_forecast=False, api.forecast() MUST stay causal!
    # Pin a single member (use_ohlc_range_mdl=False) so full-span MDL selection cannot flip
    # between B2C@UTC and B2C+PK@UTC when future OHLC bars are massively mutated.
    cfg = EngineConfig(
        bstar_members=("B2C",), bstar_zones=("UTC",), var_mode="eb_winsor",
        use_ohlc_range_mdl=False, causal_return_forecast=False,
    )
    fc1 = api.forecast(df1, days=120, horizons=(12, 288), config=cfg)

    # 1) Mutate contemporaneous flow[t0] by +1e6
    df_flow = df1.copy()
    df_flow.loc[t0_idx, "flow"] += 1e6
    fc_flow = api.forecast(df_flow, days=120, horizons=(12, 288), config=cfg)

    # 2) Mutate ALL columns at all bars strictly > t0
    df_fut = df1.copy()
    fut = df_fut.index > t0_idx
    df_fut.loc[fut, "close"] = 99999.0
    df_fut.loc[fut, "open"] = 99999.0
    df_fut.loc[fut, "high"] = 123456.0
    df_fut.loc[fut, "low"] = 12345.0
    df_fut.loc[fut, "ret"] = 0.35
    df_fut.loc[fut, "flow"] = -1e5
    df_fut.loc[fut, "volume"] = 1e12
    df_fut.loc[fut, "oi"] = 1e15
    fc_fut = api.forecast(df_fut, days=120, horizons=(12, 288), config=cfg)

    r1 = fc1.loc[fc1["ts"] == t0_ts]
    rf = fc_flow.loc[fc_flow["ts"] == t0_ts]
    rt = fc_fut.loc[fc_fut["ts"] == t0_ts]
    assert len(r1) == 1 and len(rf) == 1 and len(rt) == 1

    # 1-step density & variance at t0 must be invariant to flow[t0]
    for col in ("mu_bp", "sigma_bp", "dof", "var_bp2"):
        assert float(rf[col].iloc[0]) == float(r1[col].iloc[0]), f"same-bar flow leak in {col}"
    # ALL columns (including F_{t0} multi-step var_12_bp2, var_288_bp2) must be invariant to bars > t0
    for col in ("mu_bp", "sigma_bp", "dof", "var_bp2", "var_12_bp2", "var_288_bp2"):
        assert float(rt[col].iloc[0]) == float(r1[col].iloc[0]), f"future leak in {col}"

    # Also verify B2C+PK@UTC (causal Parkinson range member) is bit-exact causal at t0
    from market_theory_engine.baseline import ladder
    from market_theory_engine.stream import build_stream

    s1 = build_stream(df1, days=120)
    sf = build_stream(df_flow, days=120)
    st = build_stream(df_fut, days=120)
    m1, F1 = ladder.fit_member(s1, "r", "B2C+PK@UTC", cfg, H=(12,), causal_return=True)
    mf, Ff = ladder.fit_member(sf, "r", "B2C+PK@UTC", cfg, H=(12,), causal_return=True)
    mt, Ft = ladder.fit_member(st, "r", "B2C+PK@UTC", cfg, H=(12,), causal_return=True)
    pos = int(np.flatnonzero(s1.ts == t0_ts)[0])
    for key in ("mu", "sig", "nu", "vh12"):
        g1 = float(ladder.to_grid(m1, F1, key)[pos])
        assert float(ladder.to_grid(mf, Ff, key)[pos]) == g1, f"B2C+PK same-bar flow leak in {key}"
        assert float(ladder.to_grid(mt, Ft, key)[pos]) == g1, f"B2C+PK future leak in {key}"


def test_mtegen_v3_ohlc_and_pandas_units():
    """MTEGenV3 fits cleanly and simulates valid OHLCV deterministically on ns and us timestamps."""
    from market_theory_engine.baseline.generator import MTEGenV3
    n = 1500
    rng = np.random.default_rng(7)
    ts_ns = pd.date_range("2023-01-01", periods=n, freq="60min", tz="UTC").as_unit("ns")
    ts_us = ts_ns.as_unit("us")
    ret = rng.standard_t(5, size=n) * 0.004
    close = 100.0 * np.exp(np.cumsum(ret))
    vol = rng.lognormal(10.0, 0.4, size=n)
    df = pd.DataFrame({"ts": ts_ns, "close": close, "volume": vol})
    g = MTEGenV3().fit(df)
    s1 = g.simulate(ts_ns, seed=42)
    s2 = g.simulate(ts_us, seed=42)
    assert np.all(np.isfinite(s1["ret"].to_numpy()))
    assert np.all(s1["high"] >= np.maximum(s1["open"], s1["close"]))
    assert np.all(s1["low"] <= np.minimum(s1["open"], s1["close"]))
    assert np.all(s1["volume"] >= 0.0)
    assert np.allclose(s1["ret"].to_numpy(), s2["ret"].to_numpy(), rtol=0.0, atol=1e-15)


def test_seasonal_sparse_singleton_zero_bin_no_collapse():
    """Single-bar zero-return ToD bin must NOT skip EB shrinkage or collapse below 0.15 * mean_s."""
    from market_theory_engine.baseline import seasonal
    rng = np.random.default_rng(11)
    # 10 occupied hourly bins with plenty of observations + 1 singleton bin with exact zero return
    bins = np.repeat(np.arange(10) * 12, 50)
    eps = rng.normal(0.0, 1.0, size=bins.size)
    dt = np.zeros(bins.size, dtype=np.int64)
    # Add 1 zero-return singleton bin at bin 120 (mimics US_C pre-market 10:00 UTC)
    bins = np.r_[bins, 120]
    eps = np.r_[eps, 0.0]
    dt = np.r_[dt, 0]
    s = seasonal.seasonal(eps, bins, shrink=True, harmonics=4)
    sw = seasonal.seasonal_w(eps, bins, dt, shrink=True, harmonics=4)
    assert np.all(np.isfinite(s)) and np.all(np.isfinite(sw))
    # Normalized profile must stay strictly bounded away from 0
    assert s[120] >= 0.10, f"singleton zero bin collapsed to {s[120]}"
    assert sw[0, 120] >= 0.10, f"seasonal_w singleton collapsed to {sw[0, 120]}"
    # Also verify non-shrunk mode enforces the unconditional floor
    s_noshrink = seasonal.seasonal(eps, bins, shrink=False)
    assert s_noshrink[120] >= 0.10, f"unshrunk singleton collapsed to {s_noshrink[120]}"
    # Verify seasonal_mean_eb survives singleton bin without NaN
    fm = seasonal.seasonal_mean_eb(eps, bins, harmonics=4)
    assert np.all(np.isfinite(fm))


def test_daily_parsimonious_models_grad_and_causality():
    """Daily B0, B1MG0, B1HAR0 pass analytical-gradient checks and exact future-perturbation invariance."""
    rng = np.random.default_rng(55)
    e = rng.standard_t(5, size=300)
    # B0 grad
    h0 = float(np.var(e))
    th0 = np.array([0.05, h0 * 1.1, 4.5])
    _, g0 = garch_fast.b0_t_negll_grad(e, *th0)
    fd0 = np.zeros(3)
    eps = 1e-6
    for i in range(3):
        tp, tm = th0.copy(), th0.copy()
        tp[i] += eps; tm[i] -= eps
        fd0[i] = (garch_fast.b0_t_negll_grad(e, *tp)[0] - garch_fast.b0_t_negll_grad(e, *tm)[0]) / (2.0 * eps)
    assert _rel_err(g0, fd0) < 1e-5, f"B0 grad {g0} vs {fd0}"
    # HAR-t grad
    heps = max(0.05 * h0, 1e-12)
    thh = np.array([0.02, -0.2, 0.25, 0.3, 0.25, 5.0])
    _, gh = garch_fast.har_t_negll_grad(e, *thh, h0, heps)
    fdh = np.zeros(6)
    for i in range(6):
        tp, tm = thh.copy(), thh.copy()
        tp[i] += eps; tm[i] -= eps
        fdh[i] = (garch_fast.har_t_negll_grad(e, *tp, h0, heps)[0] - garch_fast.har_t_negll_grad(e, *tm, h0, heps)[0]) / (2.0 * eps)
    assert _rel_err(gh, fdh) < 1e-4, f"HAR-t grad {gh} vs {fdh}"

    # Strict causality across B0, B1MG0, B1HAR0 on daily bars
    nd = 400
    ts = pd.date_range("2020-01-01", periods=nd, freq="1D", tz="UTC")
    ret = rng.standard_t(5, size=nd) * 0.01
    close = 100.0 * np.exp(np.cumsum(ret))
    df1 = pd.DataFrame({"ts": ts, "close": close, "ret": ret})
    cut = pd.Timestamp("2020-10-01", tz="UTC")
    df2 = df1.copy()
    df2.loc[df2["ts"] >= cut, "ret"] = 0.50
    df2.loc[df2["ts"] >= cut, "close"] = 99999.0
    for mem in ("B0", "B1MG0", "B1HAR0"):
        cfg = EngineConfig(daily_bstar_members=(mem,), bstar_zones=("UTC",), var_mode="eb_winsor")
        fc1 = api.forecast(df1, days=None, horizons=(1, 5), config=cfg)
        fc2 = api.forecast(df2, days=None, horizons=(1, 5), config=cfg)
        m = (fc1["ts"] < cut).to_numpy()
        assert m.sum() > 100
        for col in ("mu_bp", "sigma_bp", "dof", "var_bp2", "var_1_bp2", "var_5_bp2"):
            assert np.array_equal(fc1.loc[m, col].to_numpy(), fc2.loc[m, col].to_numpy()), f"{mem} leak in {col}"

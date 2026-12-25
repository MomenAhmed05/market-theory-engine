"""Product-layer tests: public API, JSON serializability, tradeable holdout, check, card, reports, CLI, MCP."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

import market_theory_engine as mte
from market_theory_engine import api, check, cli, mcp_server, report
from market_theory_engine.tradeable import tradeable as tradeable_fn


def _make_synth_df(days: int = 120, seed: int = 42, plant_clock: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 288
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    z = rng.standard_t(6, size=n) * 0.0005
    if plant_clock:
        tod = np.asarray(ts.hour * 12 + ts.minute // 5)
        z[tod == 14 * 12] += 0.0020
    close = 100.0 * np.exp(np.cumsum(z))
    op = np.r_[100.0, close[:-1]]
    return pd.DataFrame({"ts": ts, "open": op, "close": close, "ret": z, "volume": np.full(n, 10.0)})


def test_exports_and_mcp_tools():
    assert mte.__version__.startswith("1.4.1")
    for sym in ("scan", "forecast", "date", "scan_panel", "tradeable", "describe", "prepare", "MTEGenV3"):
        assert hasattr(mte, sym)
    assert {f.__name__ for f in mcp_server.TOOLS} == {"mte_check", "mte_check_file", "mte_forecast", "mte_date_file", "mte_panel_file", "mte_scorecard"}
    sc = mcp_server.mte_scorecard()
    assert "1.3.0" in sc and "72/72" in sc and "0/1,000" in sc and "51/116" in sc and "0/51" in sc


def test_scan_json_serializable_and_grids_cache(tmp_path: pathlib.Path, monkeypatch):
    df = _make_synth_df(days=90, seed=7)
    cfg = mte.EngineConfig(bstar_members=("B1MT",), bstar_zones=("UTC",), families=("CLOCK-LOC",))
    res = api.scan(df, days=90, config=cfg)
    assert "_grids_full" not in res and "_grids" not in res
    s_json = json.dumps(res)
    assert isinstance(s_json, str) and len(s_json) > 50
    assert api._lookup_grids(res, len(df)) is not None

    def _boom(*args, **kwargs):
        raise AssertionError("should have reused _GRIDS_CACHE")

    monkeypatch.setattr(api._ladder, "fit_member", _boom)
    monkeypatch.setattr(api._ladder, "ladder", _boom)
    dates = api.date(df, findings=res, days=90, config=cfg)
    assert isinstance(dates, list)


def test_tradeable_holdout_dst_fill_interval_per_bar():
    df = _make_synth_df(days=120, seed=11, plant_clock=True)
    ts = pd.DatetimeIndex(df["ts"])
    scan_end = ts[90 * 288 - 1]
    holdout_from = ts[90 * 288]
    search_end = ts[60 * 288]

    res = {
        "world_meta": {"start": str(ts[0]), "end": str(scan_end), "days": 90, "n_bars": 90 * 288},
        "search_end": str(search_end),
        "accepted": [
            {"family": "CLOCK-LOC", "actor": ["DAILY_14:00", "PRICE+", 1], "G": 20.0, "p": 0.001},
            {
                "family": "CLOCK-RET",
                "program": {"slot_bar": 15 * 12 + 30 // 5, "slot": "15:30", "zone": "NY", "T": 12, "kernel": "PRICE", "mode": "in", "w": 2},
                "G": 5.0,
                "p": 0.01,
            },
        ],
    }

    with pytest.raises(ValueError, match="strictly after"):
        tradeable_fn(df, res, cost_bp=5.0, days=120, holdout_from=scan_end)

    tr_none = tradeable_fn(df.iloc[: 90 * 288], res, cost_bp=5.0, days=90)
    assert tr_none[0]["verdict"] == "NOT ASSESSED"
    assert "same_window" in tr_none[0]

    tr_win = tradeable_fn(df, res, cost_bp=5.0, days=120, holdout_from=holdout_from, fill="open", interval="t")
    assert tr_win[0]["verdict"] == "TRADEABLE"
    assert tr_win[0]["fill"] == "open"
    assert tr_win[0]["interval_method"] == "t"
    assert tr_win[1]["computable"] is True
    assert tr_win[1]["n_firings"] > 0

    tr_lose = tradeable_fn(df, res, cost_bp=50.0, days=120, holdout_from=holdout_from)
    assert tr_lose[0]["verdict"] == "NOT TRADEABLE"

    cvec = np.full(len(df), 5.0)
    tr_vec = tradeable_fn(df, res, cost_bp=cvec, days=120, holdout_from=holdout_from)
    assert tr_vec[0]["cost_bp_kind"] == "per_bar"
    assert tr_vec[0]["verdict"] == "TRADEABLE"


def test_check_card_reports_and_cli_subcommands(tmp_path: pathlib.Path, monkeypatch):
    df = _make_synth_df(days=90, seed=19, plant_clock=False)
    pq = tmp_path / "toy.parquet"
    df.to_parquet(pq, index=False)

    orig_scan = api.scan

    def _fast_scan(data, days=None, families=None, oov=None, config=None):
        cfg = config or mte.EngineConfig(bstar_members=("B1MT",), bstar_zones=("UTC",), families=("DATED",))
        return orig_scan(data, days=days, config=cfg)

    monkeypatch.setattr(api, "scan", _fast_scan)

    out_dir = tmp_path / "out_check"
    rec = check.check(str(pq), days=90, out=str(out_dir), card=True, cost_bp=10.0, holdout_days=20, run_date=True, report=True)
    assert pathlib.Path(rec["paths"]["result"]).exists()
    assert pathlib.Path(rec["paths"]["findings"]).exists()
    assert pathlib.Path(rec["paths"]["card"]).stat().st_size > 5000
    assert pathlib.Path(rec["paths"]["report_md"]).read_text(encoding="utf-8").startswith("# Market Theory Engine")
    html_txt = pathlib.Path(rec["paths"]["report_html"]).read_text(encoding="utf-8")
    assert "<!doctype html>" in html_txt and "http://" not in html_txt and "https://" not in html_txt
    assert "holdout" in rec and "tradeable" in rec and "dates" in rec

    fake_res = {
        "engine_version": mte.__version__,
        "world_meta": rec["window"],
        "search_end": rec["search_end"],
        "B_star": {"r": "B1MT@UTC", "f": "none"},
        "accepted": [{"family": "CLOCK-RET", "program": {"slot": "15:30", "zone": "NY", "T": 72, "kernel": "PRICE", "mode": "in", "w": 6}, "G": 22.0, "p": 0.001}],
        "S2_confirm": {"candidates": [{"family": "CLOCK-RET", "G_confirm": 10.5, "p_confirm": 0.002, "kept": True}]},
    }
    fake_dates = [{"declared": True, "direction": "starts", "date": "2024-02-10", "p": 0.005, "ci90_days": [38, 42]}]
    md = report.render_markdown("toy", fake_res, dates=fake_dates)
    assert "15:30 New York time" in md and "starts on 2024-02-10" in md

    fc_out = tmp_path / "toy_fc.parquet"
    assert cli.main(["forecast", str(pq), "--days", "90", "--horizons", "12", "-o", str(fc_out)]) == 0
    assert "var_12_bp2" in pd.read_parquet(fc_out).columns

    dt_out = tmp_path / "toy_dates.json"
    assert cli.main(["date", str(pq), "--findings", rec["paths"]["findings"], "--days", "90", "-o", str(dt_out)]) == 0
    assert isinstance(json.loads(dt_out.read_text(encoding="utf-8")), list)

    panel_in = tmp_path / "panel.npy"
    np.save(panel_in, np.random.default_rng(3).normal(size=(8, 6, 40)))
    panel_out = tmp_path / "panel_res.json"
    assert cli.main(["panel", str(panel_in), "--max-days", "4", "-o", str(panel_out)]) == 0
    assert "detected" in json.loads(panel_out.read_text(encoding="utf-8"))

    gen_out = tmp_path / "gen.parquet"
    assert cli.main(["generate", str(pq), "--n-bars", "576", "--seed", "2", "-o", str(gen_out)]) == 0
    assert len(pd.read_parquet(gen_out)) == 576

    cli_chk_out = tmp_path / "cli_chk"
    assert cli.main(["check", str(pq), "--days", "90", "--no-card", "--report", "-o", str(cli_chk_out)]) == 0
    assert (cli_chk_out / "toy_report.html").exists()

    mcp_out = mcp_server.mte_check_file(str(pq), days=90, cost_bp=10.0, holdout_days=20)
    assert "holdout  2024-" in mcp_out and "not used by the search" in mcp_out
    assert "holdout_days needs cost_bp" in mcp_server.mte_check_file(str(pq), days=90, holdout_days=20)

    oov_txt = check.plain({
        "family": "OOV",
        "program": {"kernel": "FLOW", "feature": "lv0", "side": 1, "thr": 1.2, "depth": 2, "feature2": "sf6", "side2": 1, "thr2": 2.0, "sign_feat": "fr0", "w_post": 3},
    })
    assert "signed by fr0" in oov_txt and "and sf6 >= 2" in oov_txt
    assert sys.version_info >= (3, 10)


def test_as_program_preserves_top_level_bars():
    from market_theory_engine.discovery import program as prog_mod
    from market_theory_engine.stream import build_stream

    df = _make_synth_df(days=60, seed=5)
    s = build_stream(df, days=60)
    item = {
        "family": "OOV",
        "program": {"feature": "z0", "side": 1, "thr": 99.0, "w_post": 3, "kernel": "LOC"},
        "bars": np.array([10, 12, 10], dtype=np.int64),
        "G": 12.0,
        "p": 0.01,
    }
    got = prog_mod.episode_bars(s, item)
    assert np.array_equal(got, np.array([10, 12], dtype=np.int64))


def test_oov_episode_bars_for_grids_exact():
    from market_theory_engine.discovery import oov
    from market_theory_engine.stream import build_stream

    rng = np.random.default_rng(123)
    df = _make_synth_df(days=15, seed=123)
    df["flow"] = rng.normal(0.0, 1.0, size=len(df))
    s = build_stream(df, days=None, enforce_min_days=False)
    n = s.ts.size
    grids = {
        "r": {"z": rng.normal(0.0, 1.0, size=n), "nu": np.full(n, 6.0)},
        "f": {"z": rng.normal(0.0, 1.0, size=n), "nu": np.full(n, 6.0)},
    }
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    blk = np.where(s.presample, -1, blk0 - b0).astype(np.int64)
    zr, zf = oov._residualize_oov(s, grids["r"]["z"], grids["r"]["nu"], grids["f"]["z"], grids["f"]["nu"], blk, True, 30.0)
    F = oov.build_features(s, zr, zf)

    prog_unsigned = {"feature": "z0", "side": 1, "thr": 1.0, "w_post": 3, "kernel": "LOC"}
    tick_u = oov._trigger_from_F(F, prog_unsigned)
    expected_u = np.flatnonzero(oov._episode_mask(tick_u, 3))
    got_u = oov.episode_bars_for_grids(s, prog_unsigned, grids, prior_n0=30.0)
    assert np.array_equal(got_u, expected_u)

    prog_abs = {"feature": "z0", "side": 0, "thr": 1.0, "w_post": 3, "kernel": "LOC"}
    tick_a = oov._trigger_from_F(F, prog_abs)
    assert np.array_equal(tick_a, np.isfinite(F["z0"].to_numpy()) & (np.abs(F["z0"].to_numpy()) >= 1.0))
    got_a = oov.episode_bars_for_grids(s, prog_abs, grids, prior_n0=30.0)
    assert np.array_equal(got_a, np.flatnonzero(oov._episode_mask(tick_a, 3)))
    assert "|z0| >= 1" in api.describe({"family": "OOV", "program": {**prog_abs, "q": 0.05}})
    assert "|z0| >= 1" in check.plain({"family": "OOV", "program": prog_abs})

    prog_signed = {"feature": "z0", "side": 1, "thr": 1.0, "w_post": 3, "kernel": "LOC", "sign_feat": "f0"}
    tick_s = oov._trigger_from_F(F, prog_signed)
    tk_s = np.where(tick_s, np.sign(np.nan_to_num(F["f0"].to_numpy(dtype=np.float64), nan=0.0)), 0.0)
    expected_s, _ = oov._episode_from_signed_ticks(tk_s, 3)
    got_s = oov.episode_bars_for_grids(s, prog_signed, grids, prior_n0=30.0)
    assert np.array_equal(got_s, np.unique(np.asarray(expected_s, dtype=np.int64)))


def test_statex_periodic_dated_confirm_fixes():
    from market_theory_engine.discovery import families, pipeline
    from market_theory_engine.stream import build_stream

    rng = np.random.default_rng(77)
    df = _make_synth_df(days=90, seed=77)
    n = len(df)
    flow = rng.normal(0.0, 1.0, size=n)
    z = rng.standard_t(6, size=n)
    big = np.abs(np.r_[0.0, flow[:-1]]) > 2.1
    z[big] -= 1.8 * np.sign(np.r_[0.0, flow[:-1]][big])
    df["flow"] = flow
    df["ret"] = z * 0.0005
    df["close"] = 100.0 * np.exp(np.cumsum(df["ret"].to_numpy()))
    s = build_stream(df, days=90)
    grids = {
        "r": {"z": z, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 5.0)},
        "f": {"z": flow, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 1.0)},
    }
    conf = np.arange(n) >= int(n * 2 / 3)
    cfg = mte.EngineConfig()

    sx_item = {"family": "STATE-X", "program": {"state": "FLV1", "level": 0.02, "side": "abs", "kernel": "SIGN-", "w_post": 3}}
    G_sx, p_sx, h_sx = pipeline._confirm_gain_and_null(s, grids, sx_item, conf, 0.01, 11, cfg)
    assert G_sx > 20.0 and p_sx <= 0.01 and h_sx[0] > 0.0 and h_sx[1] > 0.0
    eps, dirs = families.statex_program_episodes(s, grids, sx_item["program"], cfg)
    assert eps.size > 0 and dirs is not None and dirs.size == eps.size

    z_vol = rng.standard_t(6, size=n)
    z_vol[np.arange(n) % 45 == 5] *= 4.0
    grids_v = {
        "r": {"z": z_vol, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 5.0)},
        "f": {"z": np.full(n, np.nan), "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 1.0)},
    }
    per_item = {"family": "PERIODIC", "period_bars": 45, "phase_bar": 5, "kernel": "VOL", "w_post": 1}
    G_pv, p_pv, _ = pipeline._confirm_gain_and_null(s, grids_v, per_item, conf, 0.01, 13, cfg)
    assert G_pv > 5.0 and p_pv <= 0.01

    zf_p = rng.normal(0.0, 1.0, size=n)
    zf_p[np.arange(n) % 45 == 7] += 2.0
    grids_pf = {
        "r": {"z": rng.standard_t(6, size=n), "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 5.0)},
        "f": {"z": zf_p, "nu": np.full(n, 6.0), "mu": np.zeros(n), "sig": np.full(n, 1.0)},
    }
    per_f = {"family": "PERIODIC", "period_bars": 45, "phase_bar": 7, "kernel": "FLOW+", "w_post": 1}
    G_pf, p_pf, _ = pipeline._confirm_gain_and_null(s, grids_pf, per_f, conf, 0.01, 17, cfg)
    assert G_pf > 10.0 and p_pf <= 0.01

    dated_item = {"family": "DATED", "program": {"day_set": "FIRST_FRIDAY", "clock_bin": 162, "zone": "UTC", "w_post": 6, "kernel": "VOL"}}
    G_d, p_d, _ = pipeline._confirm_gain_and_null(s, grids, dated_item, conf, 0.01, 19, cfg)
    assert (G_d <= 0.0 and p_d == 1.0) or (0.0 < p_d <= 1.0)


def test_gpd_fallback_and_oov_exclude_cols():
    from market_theory_engine.discovery import families, nulls, oov

    rng = np.random.default_rng(7)
    raw = -10.0 + (rng.pareto(0.8, size=5000))
    raw = np.clip(raw, -10.0, 1.0)
    vals, taus, ks, drawn, n_full, dec = nulls.run_sequential(
        {"X": 50.0},
        lambda j: {"X": float(raw[j % raw.size])},
        alpha_family=0.001,
        tail_gpd={"frac": 0.1, "n0": 200},
        need_positive=True,
    )
    assert dec["X"]["mode"] == "full_fallback"
    assert 50.0 > taus["X"] and ks["X"] == 0 and drawn == n_full

    n = 1000
    F = pd.DataFrame({"az0": np.arange(n, dtype=float), "z0": rng.normal(size=n)})
    hit = F["az0"].to_numpy() >= 950.0
    smask = np.ones(n, dtype=bool)
    r_all = oov._distill_rules(F, hit, smask)
    r_exc = oov._distill_rules(F, hit, smask, exclude_cols=("az0",))
    assert r_all is not None and r_all["feature"] == "az0"
    assert r_exc is not None and r_exc["feature"] == "z0"

    for bad in (12, 16, 18, 24, 32, 36, 48, 64, 72, 96, 108, 144, 192, 288, 384, 432, 576):
        assert bad not in families.PERIODS
    for good in (17, 25, 60, 84):
        assert good in families.PERIODS

    z0_arr = F["z0"].to_numpy()
    x_one_blk = np.where(np.arange(n) < 200, 50.0, rng.normal(scale=0.01, size=n))
    blk_t = np.repeat(np.arange(4), n // 4)
    F2 = pd.DataFrame({"bad_blk": x_one_blk, "good_all": z0_arr})
    hit2 = (x_one_blk > 10.0) | (z0_arr > np.quantile(z0_arr, 0.98))
    rules_mb = oov._distill_rules_topk(F2, hit2, smask, top_k=3, blk=blk_t, min_blocks=2)
    assert rules_mb and rules_mb[0]["feature"] == "good_all"
    assert not any(r["feature"] == "bad_blk" and r["side"] == 1 for r in rules_mb)
    ef = oov._exp_fwd_target(np.arange(20, dtype=np.float64), w=6, decay=0.7)
    assert np.isfinite(ef[0]) and np.isnan(ef[-1]) and ef[0] > 1.0 and ef[0] < 6.0


def test_card_texts_fit_and_keep_the_level(tmp_path):
    from PIL import Image

    from market_theory_engine import card

    s = ("When its price move over the last 15 minutes is among the lowest 5% of its recent past: buying pressure "
         "follows over the next 3 five-minute bars (15 minutes)")
    assert card._short(s)[:2] == ("Lowest 5%: price move, last 15 minutes", "Buying pressure follows over the next 15 minutes")
    assert all(card._width(x, "sans", 17) <= 300 for x in card._wrap("word " * 60, "sans", 17, 300))
    ts = pd.date_range("2024-01-01", periods=5000, freq="5min", tz="UTC")
    frame = pd.DataFrame({"ts": ts, "close": 100 + np.sin(np.arange(5000) / 200)})
    res = {"accepted": [], "families": {}, "search_end": str(ts[3000]), "world_meta": {"start": str(ts[0]), "end": str(ts[-1]), "days": 18, "n_bars": 5000}}
    out = card.verdict_card("TESTUSDT_um", frame, res, tmp_path / "c.png")
    assert Image.open(out).size == (2160, 2700)


def test_window_text_shows_the_days_in_the_file():
    from market_theory_engine.report import _span

    meta = {"start": "2023-04-21 00:00:00+00:00", "end": "2023-10-17 23:55:00+00:00", "days": 730, "n_bars": 51840, "bar_minutes": 5}
    assert _span(meta) == "180 days, 51,840 5-minute bars"
    assert _span({"days": 730, "n_bars": 10}) == "730 days, 10 bars"


def test_last_day_is_kept_when_it_is_complete():
    from market_theory_engine.stream import build_stream

    for freq, per_day, hours in (("5min", 288, None), ("1h", 24, None), ("4h", 6, None), ("1h", 24, (14, 20))):
        ts = pd.date_range("2024-01-01", periods=per_day * 70, freq=freq, tz="UTC")
        if hours:
            ts = ts[(ts.hour >= hours[0]) & (ts.hour <= hours[1])]
        d = pd.DataFrame({"ts": ts, "close": 100 + np.sin(np.arange(len(ts)))})
        end = lambda q: pd.DatetimeIndex(build_stream(q, days=None, presample_days=5).ts)[-1].normalize()
        assert end(d) == ts[-1].normalize(), (freq, hours)
        assert end(d.iloc[:-1]) == ts[-1].normalize() - pd.Timedelta(days=1), (freq, hours)


def test_round_price_levels_use_no_later_price():
    """The size of a round level follows the price at that bar. A later price must not change it."""
    from market_theory_engine.config import EngineConfig
    from market_theory_engine.discovery.families import _round_step, _sx_state_vars
    from market_theory_engine.stream import build_stream

    assert np.allclose(_round_step(np.array([0.11, 0.24, 0.3, 0.8, 0.6, 9.0])), [0.1, 0.25, 0.25, 1.0, 0.5, 10.0])
    n, cut = 70 * 288, 50 * 288
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    r = np.random.default_rng(4).standard_t(5, n) * 1e-3
    out = []
    for up in (0.0, 3e-4):                                                  # the second future rises about sixfold
        s = build_stream(pd.DataFrame({"ts": ts, "close": 100 * np.exp(np.cumsum(r + up * (np.arange(n) >= cut)))}), days=None)
        z = np.zeros(s.ts.size)
        out.append(_sx_state_vars(s, z, z, EngineConfig()))
    for k in ("RLVL_0.005", "RLVL_0.01", "RLVL_0.025"):
        a, b = (np.asarray(o[k], float) for o in out)
        assert np.array_equal(a[: cut + 1], b[: cut + 1], equal_nan=True) and not np.array_equal(a, b, equal_nan=True)


def test_panel_command_does_not_call_news_a_seller(tmp_path, capsys):
    """Prices that are pushed for 3 days and stay are news; `mte panel` says so, and --keep-news still shows the push."""
    from market_theory_engine import cli

    g = np.random.default_rng(0)
    x, w = g.standard_normal((60 * 6, 150)), g.standard_normal(150)
    x[54 * 6:57 * 6] += 0.3 * w
    news = x[: 59 * 6].copy()
    x[57 * 6:59 * 6] -= 0.225 * w
    for name, arr, extra, found in (("news", news, [], False), ("news", news, ["--keep-news"], True), ("seller", x[: 59 * 6], [], True)):
        np.save(tmp_path / f"{name}.npy", arr)
        assert cli.main(["panel", str(tmp_path / f"{name}.npy"), "-o", str(tmp_path / "o.json"), *extra]) == 0
        text = capsys.readouterr().out
        assert ("FORCED SELLER   found" in text) is found
        assert ("more like news" in text) is (not found)

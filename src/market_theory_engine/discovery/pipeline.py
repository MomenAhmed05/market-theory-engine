"""In-memory zero-global discovery pipeline with two-stage search and confirmation."""
from __future__ import annotations

from functools import partial
import time

import numpy as np
import pandas as pd

from ..baseline import ladder as _ladder
from ..config import EngineConfig
from ..parallel import run_all
from ..stream import MarketStream
from . import echo, exact, families, fitting, nulls, oov
from .program import episode_bars

EXACT_FROM = 12          # bar size in 5-minute steps (one hour) from which one market always gets the exact search


def slice_stream(s: MarketStream, end_ts: pd.Timestamp | None = None, start_ts: pd.Timestamp | None = None) -> MarketStream:
    """Slice a MarketStream strictly in-memory by UTC timestamp (zero temp parquet I/O)."""
    ts = pd.DatetimeIndex(s.ts)
    m = np.ones(ts.size, dtype=bool)
    if start_ts is not None:
        m &= np.asarray(ts >= pd.Timestamp(start_ts))
    if end_ts is not None:
        m &= np.asarray(ts < pd.Timestamp(end_ts))
    idx = np.flatnonzero(m)
    if idx.size == 0:
        raise ValueError("empty stream slice")
    return MarketStream(
        instrument=s.instrument,
        ts=ts[idx],
        ts_sec=s.ts_sec[idx],
        day_index=s.day_index[idx],
        r=s.r[idx],
        f=s.f[idx],
        o=s.o[idx],
        valid=s.valid[idx],
        close=s.close[idx],
        volume=s.volume[idx],
        oi=s.oi[idx],
        block=s.block[idx],
        presample=s.presample[idx],
        tod=s.tod[idx],
        tod_UTC=s.tod_UTC[idx],
        tod_NY=s.tod_NY[idx],
        tod_LON=s.tod_LON[idx],
        dow=s.dow[idx],
        local_date=s.local_date[idx],
        caldays=s.caldays[idx] if s.caldays is not None else None,
        bar_steps=s.bar_steps,
        has_flow=s.has_flow,
        has_ohlc=s.has_ohlc,
        oi_varies=s.oi_varies,
        open=s.open[idx] if s.open is not None else None,
        high=s.high[idx] if s.high is not None else None,
        low=s.low[idx] if s.low is not None else None,
        exo={k: v[idx] for k, v in s.exo.items()},
        cal_cols={k: v[idx] for k, v in s.cal_cols.items()},
        meta=dict(s.meta, n_bars=int(idx.size)),
        settle=s.settle[idx] if s.settle is not None else None,
    )


def _norm_blk(s: MarketStream) -> np.ndarray:
    blk0 = np.asarray(s.block, dtype=np.int64)
    non_pre = blk0[~s.presample]
    b0 = int(non_pre.min()) if non_pre.size else int(blk0.min())
    return np.where(s.presample, -1, blk0 - b0).astype(np.int64)


def _harmonic_detrend_flow(
    s: MarketStream,
    base_f: dict[str, np.ndarray],
    blk: np.ndarray,
    prior_n0: float,
    k_harm: int = 6,
) -> dict[str, np.ndarray]:
    """Causal low-order Fourier harmonic ToD flow-mean rival for CLOCK-FLOC.

    Removes smooth intraday session-open flow waves (wavelength >= 4h) while preserving
    sharp clock pulses (e.g. 20-min fixing windows) and keeping baseline/ untouched.
    """
    if s.bar_steps >= 288:
        return base_f
    zf = np.asarray(base_f["z"], dtype=np.float64)
    nuf = np.where(np.isfinite(base_f["nu"]), base_f["nu"], 5.0)
    idx = np.flatnonzero(np.isfinite(zf) & (blk >= 0))
    if idx.size < 500:
        return base_f
    ang = 2.0 * np.pi * s.tod_UTC[idx].astype(np.float64) / 288.0
    cols: list[tuple[np.ndarray, np.ndarray]] = [(idx, np.ones(idx.size, dtype=np.float64))]
    for h in range(1, int(k_harm) + 1):
        cols.append((idx, np.cos(h * ang)))
        cols.append((idx, np.sin(h * ang)))
    fr = fitting.fit(zf, nuf, blk, loc_cols=cols, loc_signs=[0] * len(cols), prior_n0=prior_n0)
    return {**base_f, "z": fitting.adjusted_z(zf, fr)}


def _fit_chosen_grids(s: MarketStream, best: dict[str, str], cfg: EngineConfig, solved: dict | None = None) -> dict[str, dict[str, np.ndarray]]:

    def one(fac):
        spec = best.get(fac, "none")
        if fac == "f" and (not s.has_flow or spec == "none"):
            return {k: np.full(s.ts.size, np.nan, dtype=np.float64) for k in ("z", "nu", "mu", "sig")}
        store = _ladder.carry_over(solved[fac], s, fac, spec) if solved and fac in solved else None
        m, F = _ladder.fit_member(s, fac, spec, cfg, H=(), cache=store, causal_return=True)
        return {k: _ladder.to_grid(m, F, k) for k in ("z", "nu", "mu", "sig")}

    return dict(zip(("r", "f"), run_all([partial(one, fac) for fac in ("r", "f")])))


def run_world(s: MarketStream, cfg: EngineConfig, best_override: dict[str, str] | None = None, grids_override: dict | None = None,
              solved: dict | None = None) -> dict:
    """Run all configured discovery families on one in-memory MarketStream."""
    t0 = time.perf_counter()
    fams = tuple(f for f in cfg.families if not (not s.has_flow and f in ("CLOCK-FLOC", "FLOW-STATE")))
    if best_override is not None and grids_override is not None:
        best, bits, grids = best_override, {}, grids_override
    else:
        best, bits, grids = _ladder.ladder(s, cfg=cfg, H=(), causal_return=True, keep=solved)
    t_lad = time.perf_counter() - t0
    fsec = {"ladder": round(t_lad, 2)}

    blk = _norm_blk(s)
    nblk = max(1, int(blk.max()) + 1)
    valid = np.asarray(s.valid, dtype=bool)
    base_r = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    zr = np.asarray(base_r["z"], dtype=np.float64)
    nur = np.where(np.isfinite(base_r["nu"]), base_r["nu"], 5.0)
    zf = np.asarray(grids["f"]["z"], dtype=np.float64)
    nuf = np.where(np.isfinite(grids["f"]["nu"]), grids["f"]["nu"], 5.0)
    scored = np.isfinite(zr) & (blk >= 0)
    nfam = max(1, len(fams))

    fam_res: dict[str, dict] = {}
    sched_meta = {}

    clk_kinds = tuple(k for k in ("CLOCK-LOC", "CLOCK-VOL") if k in fams)
    if clk_kinds:
        t1 = time.perf_counter()
        cr, sched_meta = families.run_clock_families(
            s, base_r, cfg, target="r", fam_names=clk_kinds, n_fam=nfam,
            tail_gpd={"frac": 0.1, "n0": 300},
        )
        fam_res.update(cr)
        fsec["CLOCK"] = round(time.perf_counter() - t1, 2)

    base_f_det = None
    if "CLOCK-FLOC" in fams and s.has_flow:
        t1 = time.perf_counter()
        base_f_raw = {k: grids["f"][k] for k in ("z", "nu", "mu", "sig")}
        base_f_det = _harmonic_detrend_flow(s, base_f_raw, blk, cfg.prior_n0)
        cf, _ = families.run_clock_families(
            s, base_f_det, cfg, target="f", fam_names=("CLOCK-LOC",), n_fam=nfam,
            seed_rot=89_100_000, tail_gpd={"frac": 0.1, "n0": 300},
        )
        fam_res["CLOCK-FLOC"] = cf["CLOCK-LOC"]
        fsec["CLOCK-FLOC"] = round(time.perf_counter() - t1, 2)

    # Remove accepted CLOCK actors (including CLOCK-FLOC from fc) before PERIODIC / DATED / STATE-X / CLOCK-RET
    zc, fc = zr.copy(), zf.copy()
    if any(f in fams for f in ("PERIODIC", "DATED", "STATE-X", "CLOCK-RET")):
        clocks_all = families.clock_menu(s, cfg.cond_set)
        ctx = families.DailyContext(s, base_r, clocks_all)
        for fk in ("CLOCK-LOC", "CLOCK-VOL"):
            for x in fam_res.get(fk, {}).get("accepted", []):
                cols = ctx.actor_cols(tuple(x["actor"]))
                loc = [(c[1], c[2]) for c in cols if c[0] == "loc"]
                sc = [(c[1], c[2]) for c in cols if c[0] == "scale"]
                lsg = [c[3] for c in cols if c[0] == "loc"] or None
                fr = fitting.fit(zc, nur, blk, loc_cols=loc, scale_cols=sc, loc_signs=lsg, prior_n0=cfg.prior_n0)
                zc = fitting.adjusted_z(zc, fr)
        if s.has_flow and fam_res.get("CLOCK-FLOC", {}).get("accepted"):
            s_fl = MarketStream(**{**s.__dict__, "r": np.asarray(s.f, dtype=np.float64)})
            base_f = base_f_det if base_f_det is not None else {k: grids["f"][k] for k in ("z", "nu", "mu", "sig")}
            ctx_f = families.DailyContext(s_fl, base_f, clocks_all)
            for x in fam_res["CLOCK-FLOC"]["accepted"]:
                cols = ctx_f.actor_cols(tuple(x["actor"]))
                loc = [(c[1], c[2]) for c in cols if c[0] == "loc"]
                sc = [(c[1], c[2]) for c in cols if c[0] == "scale"]
                lsg = [c[3] for c in cols if c[0] == "loc"] or None
                fr = fitting.fit(fc, nuf, blk, loc_cols=loc, scale_cols=sc, loc_signs=lsg, prior_n0=cfg.prior_n0)
                fc = fitting.adjusted_z(fc, fr)

    if "DATED" in fams:
        t1 = time.perf_counter()
        fam_res["DATED"] = families.run_dated(s, zc, nur, blk, valid, cfg, n_fam=nfam)
        fsec["DATED"] = round(time.perf_counter() - t1, 2)

    if "PERIODIC" in fams:
        t1 = time.perf_counter()
        pr, zc, fc = families.run_periodic(
            zc, nur, fc, nuf, blk, valid, scored, (288, 12, 12, 25), cfg, n_fam=nfam,
        )
        fam_res["PERIODIC"] = pr
        fsec["PERIODIC"] = round(time.perf_counter() - t1, 2)

    if "STATE-X" in fams:
        t1 = time.perf_counter()
        fam_res["STATE-X"] = families.run_statex(s, zc, nur, fc, nuf, blk, nblk, valid, cfg, n_fam=nfam)
        fsec["STATE-X"] = round(time.perf_counter() - t1, 2)

    if "CLOCK-RET" in fams:
        t1 = time.perf_counter()
        fam_res["CLOCK-RET"] = families.run_clock_ret(s, zc, nur, fc, nuf, blk, valid, cfg, n_fam=nfam)
        fsec["CLOCK-RET"] = round(time.perf_counter() - t1, 2)

    acc = []
    for fk, v in fam_res.items():
        if fk in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC", "PERIODIC"):
            acc.extend({"family": fk, **x} for x in v.get("accepted", []))
        elif fk == "STATE-X" and v.get("accepted_list"):
            for x in v["accepted_list"]:
                acc.append({"family": fk, "program": x["program"], "I": x["I_exact"], "G": x["I_exact"], "p": x["p"], "class": x["class"], "bars": x["bars"]})
        elif fk in ("CLOCK-RET", "DATED") and v.get("accepted"):
            acc.append({"family": fk, "program": v["best"], "G": v["G_exact"], "p": v["p"], **({"sign": v["sign"]} if fk == "CLOCK-RET" else {})})

    return {
        "world": s.instrument,
        "n_bars": int(s.r.size),
        "B_star": best,
        "ladder_bits": bits,
        "families": fam_res,
        "accepted": acc,
        "schedule_prior": sched_meta,
        "family_sec": fsec,
        "finding": "nothing found" if not acc else f"{len(acc)} accepted program(s)",
        "sec": round(time.perf_counter() - t0, 2),
        "_grids": grids,
    }


def _confirm_gain_and_null(
    s: MarketStream,
    grids: dict,
    item: dict,
    conf_mask: np.ndarray,
    alpha_c: float,
    seed: int,
    cfg: EngineConfig,
) -> tuple[float, float, tuple[float, float]]:
    """Confirm one candidate program on ``conf_mask`` using safe shifts + 2-half stability check."""
    fam = item["family"]
    n = s.ts.size
    cix = np.flatnonzero(conf_mask)
    h1 = np.zeros(n, dtype=bool)
    h2 = np.zeros(n, dtype=bool)
    if cix.size:
        h1[cix[: cix.size // 2]] = True
        h2[cix[cix.size // 2 :]] = True

    if fam == "CLOCK-RET":
        n_null = nulls.n_max(alpha_c)
        G, p, _ = families.clockret_confirm(s, grids, item["program"], conf_mask, n_null, seed, seq_a=alpha_c, prior_n0=cfg.prior_n0)
        g1, _, _ = families.clockret_confirm(s, grids, item["program"], h1, 0, seed, prior_n0=cfg.prior_n0)
        g2, _, _ = families.clockret_confirm(s, grids, item["program"], h2, 0, seed, prior_n0=cfg.prior_n0)
        return G, p, (g1, g2)

    if fam == "CLOCK-SIGNED":
        g = families.clocksigned_heldout_gains(s, grids, item["program"], n, prior_n0=cfg.prior_n0)
        return float(g[conf_mask].sum()), 0.0, (float(g[h1].sum()), float(g[h2].sum()))

    if fam == "STATE-X":
        return families.statex_confirm(s, grids, item["program"], conf_mask, alpha_c, seed, cfg)

    if fam == "DATED":
        return families.dated_confirm(s, grids, item["program"], conf_mask, alpha_c, seed, cfg)

    # General episode confirm using safe non-day-multiple circular shift null
    blk = _norm_blk(s)
    ker = str(
        (item.get("actor") or [None, ""])[1]
        if item.get("actor")
        else (item.get("program", {}).get("kernel") or item.get("kernel", ""))
    )
    is_periodic_flow = fam == "PERIODIC" and ker.startswith("FLOW")
    fac = "f" if (fam == "CLOCK-FLOC" or ker.startswith("FLOW")) else "r"
    grid_fac = _harmonic_detrend_flow(s, grids["f"], blk, cfg.prior_n0) if fam == "CLOCK-FLOC" else grids[fac]
    z = np.asarray(grid_fac["z"], dtype=np.float64)
    nu = np.where(np.isfinite(grid_fac["nu"]), grid_fac["nu"], 5.0)
    zr = np.asarray(grids["r"]["z"], dtype=np.float64)
    nur = np.where(np.isfinite(grids["r"]["nu"]), grids["r"]["nu"], 5.0)
    ep = episode_bars(s, item, cond_set=cfg.cond_set)
    ep_vals = np.ones(ep.size, dtype=np.float64)
    if fam in ("CLOCK-LOC", "CLOCK-FLOC") and item.get("actor") and ker.startswith("REVERSAL"):
        clocks_all = families.clock_menu(s, cfg.cond_set)
        s_use = s if fac == "r" else MarketStream(**{**s.__dict__, "r": np.asarray(s.f, dtype=np.float64)})
        ctx = families.DailyContext(s_use, grid_fac, clocks_all)
        cols = ctx.actor_cols(tuple(item["actor"]))
        if cols:
            ep, ep_vals = cols[0][1], cols[0][2]
    if ep.size == 0:
        return -1.0, 1.0, (-1.0, -1.0)

    z_ok = np.isfinite(z) & (blk >= 0)
    zr_ok = np.isfinite(zr) & (blk >= 0)
    nblk = max(1, int(blk.max()) + 1)
    is_vol = ker == "VOL"
    kl = 0 if is_vol else 1
    sgn_val = (1 if ker.endswith("+") else -1) if (ker.startswith("PRICE") or ker.startswith("FLOW")) else 0
    signs_arr = np.array([sgn_val], dtype=np.int64)
    ep_ok_v = np.isfinite(ep_vals) & (ep_vals != 0.0)

    def _fit_one(zt: np.ndarray, nut: np.ndarray, zt_ok: np.ndarray, b_arr: np.ndarray, v_arr: np.ndarray, sgn_u: int, mask: np.ndarray) -> float:
        m = zt_ok[b_arr] & ep_ok_v
        if not np.any(m):
            return 0.0
        bm = b_arr[m]
        vm = v_arr[m]
        o = np.argsort(bm, kind="mergesort")
        bm_s = bm[o]
        if bm_s.size > 1 and np.any(bm_s[1:] == bm_s[:-1]):
            if is_vol:
                fr = fitting.fit(zt, nut, blk, scale_cols=[(bm_s, vm[o])], prior_n0=cfg.prior_n0)
            else:
                fr = fitting.fit(zt, nut, blk, loc_cols=[(bm_s, vm[o])], loc_signs=[sgn_u], prior_n0=cfg.prior_n0)
            return float(fr.bar_gains(n)[mask].sum())
        nub = nut[bm_s]
        if cfg.prior_n0 > 0.0:
            vmed = float(np.median(nub))
            p0 = (cfg.prior_n0 * 2.0 * vmed / (vmed + 3.0)) if is_vol else (cfg.prior_n0 * (vmed + 1.0) / (vmed + 3.0))
            prec = np.array([max(p0, 1.0)], dtype=np.float64)
        else:
            prec = np.ones(1, dtype=np.float64)
        sa = np.array([sgn_u], dtype=np.int64) if sgn_u != sgn_val else signs_arr
        _, gains, _ = fitting._prequential(
            zt[bm_s], nub, blk[bm_s], vm[o][:, None].copy(), kl, sa, nblk, prec,
        )
        return float(gains[mask[bm_s]].sum())

    def _fit_bars_sum(b_arr: np.ndarray, v_arr: np.ndarray, mask: np.ndarray) -> float:
        tot = _fit_one(z, nu, z_ok, b_arr, v_arr, sgn_val, mask)
        if is_periodic_flow:
            tot += _fit_one(zr, nur, zr_ok, b_arr, v_arr, 0, mask)
        return tot

    G = _fit_bars_sum(ep, ep_vals, conf_mask)
    g1 = _fit_bars_sum(ep, ep_vals, h1)
    g2 = _fit_bars_sum(ep, ep_vals, h2)
    if not (G > 0.0):
        return G, 1.0, (g1, g2)
    n_null = nulls.n_max(alpha_c)
    rng = np.random.default_rng(seed)
    use_gpd = n_null > 250
    n_draw = n_null
    if fam == "PERIODIC":
        P_per = int(item.get("program", {}).get("period_bars", item.get("period_bars", 0)) or 0)
        w_per = int(item.get("program", {}).get("w_post", item.get("w_post", 1)) or 1)
        got_sh: list[int] = []
        while len(got_sh) < n_draw:
            cand = nulls.sample_non_day_shifts(rng, n, day_bars=288, guard_bars=12, count=max(16, (n_draw - len(got_sh)) * 2))
            for u in cand:
                ui = int(u)
                if P_per > 2 * w_per and min(ui % P_per, P_per - (ui % P_per)) < w_per:
                    continue
                if P_per > 1 and (ui % P_per) == 0:
                    continue
                got_sh.append(ui)
                if len(got_sh) >= n_draw:
                    break
        shifts = np.asarray(got_sh, dtype=np.int64)
    else:
        shifts = nulls.sample_non_day_shifts(rng, n, day_bars=288, guard_bars=12, count=n_draw)
    vals_n, taus, ks, _, _, dec = nulls.run_sequential(
        {"C": G},
        lambda j: {"C": _fit_bars_sum((ep + int(shifts[j])) % n, ep_vals, conf_mask)},
        alpha_c,
        n=n_null,
        tail_gpd={"frac": 0.1, "n0": 250} if use_gpd else None,
        need_positive=True,
    )
    if G > taus["C"]:
        p_tail = dec["C"].get("p_tail")
        p_ret = float(p_tail) if p_tail is not None else float((1.0 + ks["C"]) / (1.0 + max(1, vals_n["C"].size)))
    else:
        p_ret = 1.0
    return G, p_ret, (g1, g2)


def s2_search_confirm(s: MarketStream, cfg: EngineConfig) -> tuple[dict, dict, dict]:
    """In-memory two-stage discovery: search first 2/3, confirm last 1/3, optional OOV, dedupe >50% overlap."""
    ts = pd.DatetimeIndex(s.ts)
    cut_idx = int(ts.size * 2 / 3)
    cut_ts = ts[cut_idx]
    s_search = slice_stream(s, end_ts=cut_ts)
    solved: dict = {}
    res = run_world(s_search, cfg, solved=solved)
    old = list(res.get("accepted", []))

    grids_full = _fit_chosen_grids(s, res["B_star"], cfg, solved)
    solved.clear()
    conf_mask = np.asarray(ts >= cut_ts, dtype=bool)
    a_c = float(cfg.alpha) / max(1, len(old))
    kept = []
    clog = []

    for i, x in enumerate(old):
        G, p, halves = _confirm_gain_and_null(s, grids_full, x, conf_mask, a_c, 7000 + i, cfg)
        ok = bool(G > 0.0 and p <= a_c and all(h > 0.0 for h in halves))
        rec = {"family": x["family"], "G_confirm": float(G), "p_confirm": float(p), "G_halves": [float(h) for h in halves], "kept": ok}
        clog.append(rec)
        if ok:
            kept.append({**{k: v for k, v in x.items() if k != "bars"}, "confirm": {k: rec[k] for k in ("G_confirm", "p_confirm")}})
            if cfg.own_tries > 1 and isinstance(x.get("program"), dict) and exact.own_column(x["program"]):
                kept[-1].update(tries=int(cfg.own_tries), p_counted=min(1.0, float(p) * cfg.own_tries), holds_after_counting=bool(p * cfg.own_tries <= a_c))

    # Optional Residual OOV 2.0 (runs on full stream: fit 2/3, gate + shift null on last 1/3)
    if cfg.oov:
        oov_res = oov.run_oov_v2(s, grids_full, alpha_oov=0.05, n_null=249, seed=202612, prior_n0=cfg.prior_n0)
        for ox in oov_res.get("accepted_list", []):
            kept.append({"family": "OOV", "program": ox["program"], "G": ox["G_search"], "p": ox["p"], "bars": ox["bars"]})
        res["families"]["OOV"] = {
            **oov_res,
            "accepted_list": [{k: v for k, v in ox.items() if k != "bars"} for ox in oov_res.get("accepted_list", [])],
        }

    # Exact whole-day-flip families. Opt-in below one hour. Always from one hour on: there the older check found none of
    # 180 planted patterns, because a pattern moved by whole weeks lands on itself and few bars are left per day.
    P1 = None
    if cfg.exact or s.bar_steps >= EXACT_FROM:
        if s.bar_steps >= EXACT_FROM:
            # A forecast model that learns a strong reversal takes it out of what is left, and the search then says
            # "nothing found". So this search looks at returns with only their level and volatility taken off.
            from .exact_run import level_panel

            P1 = level_panel(s, cfg, level_only=True)
        else:
            P1 = exact.build_panel({"market": s}, {"market": grids_full})
        jo = exact.ExactScanner(P1, cfg, split=int(np.ceil(cut_idx * P1.nd / ts.size)))
        jr = jo.run()
        for fam in cfg.exact_families:
            res["families"][fam] = {"accepted": [x for x in jr["accepted"] if x["family"] == fam]}
        for c in jr["info"]["candidates"]:
            clog.append({"family": c["family"], "G_confirm": float(max(0.0, c["t_confirm"]) ** 2 / (2 * exact.LN2)),
                         "p_confirm": float(c["p_confirm"]), "kept": bool(c["kept"])})
        kept.extend(jr["accepted"])

    # Dedupe >50% episode overlap in descending score order
    order = sorted(range(len(kept)), key=lambda j: -float(kept[j].get("G") or kept[j].get("S") or kept[j].get("I") or 0.0))
    final_acc, eps, dedupe = [], [], []
    for j in order:
        x = kept[j]
        if x["family"] == "STATE-X":
            E = families.statex_program_episodes(s, grids_full, x["program"], cfg)[0]
        elif x["family"].startswith("EXACT-"):
            E = exact.episode_bars_exact(P1, cfg, x, s)
        else:
            E = episode_bars(s, x, cond_set=cfg.cond_set)
        ov = max((float(np.isin(E, e).mean()) for e in eps if E.size and e.size), default=0.0)
        dedupe.append({"family": x["family"], "overlap": ov, "dropped": ov > 0.5})
        if ov <= 0.5:
            final_acc.append({k: v for k, v in x.items() if k != "bars"})
            if E.size:
                eps.append(E)

    # Several true statements can be one edge: ask each rule again after the stronger ones
    if final_acc:
        if P1 is None:
            P1 = exact.build_panel({"market": s}, {"market": grids_full})
        for x, e in zip(final_acc, echo.mark(s, cfg, grids_full, P1, final_acc, int(s.ts_sec[cut_idx]))):
            if e is not None:
                x["echo"] = e

    res.pop("_grids", None)
    res.pop("_grids_full", None)
    res["accepted"] = final_acc
    res["finding"] = "nothing found" if not final_acc else f"{len(final_acc)} accepted program(s)"
    s2 = {
        "search_end": str(cut_ts),
        "old_rule_accepts": len(old),
        "new_rule_accepts": len(final_acc),
        "alpha_per_candidate": a_c,
        "candidates": clog,
        "dedupe": dedupe,
        "stability": True,
    }
    return res, s2, grids_full

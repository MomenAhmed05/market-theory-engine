"""Engine row for benchmark tasks D / E / F on ONE benchmark test world.

World = the test world truncated to its first 180 days (same bars as the rival test rows). Engine density on the LAST
THIRD of those bars (the engine searches the first 2/3 = worlds.train_file): per bar ll_engine = ll_B*(bar) +
accepted programs' held-out gains (worlds.score_one, summed over the test third, spread evenly per bar for D;
programs are NOT attributed per bar for E - disclosed); B* = the baseline ladder (bstar_force), Student-t on z with
the grid's mu / sig (bps -> return units).
D = mean(ll_engine - ll_B0) over test-third bars; E = B* only on the run_E event mask; F = QLIKE of the FLAT h-step
variance h x Var1(B*) (the B1MT h-step closed form is not implemented: disclosed deviation).
The engine is deterministic: the 5 common seeds give one value (seed spread 0, stated).
Usage: python -I -m market_theory_engine._engine.search_confirm WORLD.parquet OUT_DIR"""
import math
import pathlib

import numpy as np
import pandas as pd


from . import worlds
from . import pipeline


def program_bars(p90, res, x, nbar, test_s):
    """Per-bar held-out gain (bits) and log-scale effect of ONE accepted program, taken from the engine's own
    held-out scorer (worlds.score_one) by capturing the fitting.fit results it creates. The fit (or fit
    difference) whose per-bar sum over the test bars equals score_one's total is used; no match -> AssertionError."""
    from . import fitting
    cap, orig = [], fitting.fit

    def wrapped(*a, **k):
        r = orig(*a, **k)
        cap.append(r)
        return r
    fitting.fit = orig
    if x["family"] == "CLOCK-SIGNED":                  # new family: its own held-out model (gain over the rival)
        from . import family_clock_signed
        s, grids = worlds._full(p90, res["B_star"])
        g = family_clock_signed.heldout_gains(s, grids, x["program"], nbar)
        g = np.where(test_s, g, 0.0)
        return {"family": "CLOCK-SIGNED", "factor": "r", "heldout_bits": float(g.sum()), "match": "direct",
                "gain": g, "kap": np.zeros(nbar), "n_fits": 2}
    if x["family"] == "DATED":                         # its own held-out model (episode column alone)
        from . import family_dated
        s, grids = worlds._full(p90, res["B_star"])
        g = family_dated.heldout_gains(s, grids, x["program"], nbar)
        g = np.where(test_s, g, 0.0)
        return {"family": "DATED", "factor": "r", "heldout_bits": float(g.sum()), "match": "direct",
                "gain": g, "kap": np.zeros(nbar), "n_fits": 1}
    fitting.fit = wrapped
    try:
        tot = worlds.score_one(p90, dict(res, accepted=[x]), {})["engine_test_bits"]
    finally:
        fitting.fit = orig
    fam = x["family"]
    prog = x.get("program") if isinstance(x.get("program"), dict) else {}
    factor = "f" if fam == "FLOW-STATE" or prog.get("kernel") == "FLOW" else "r"

    def arr(fr, attr):
        o = np.zeros(nbar)
        v = getattr(fr, attr)
        if v is not None:
            o[fr.bars] = v
        return o
    cands = []
    if cap:
        cands.append(("last", arr(cap[-1], "gains"), arr(cap[-1], "kap")))
    if len(cap) >= 2:
        cands.append(("last-prev", arr(cap[-1], "gains") - arr(cap[-2], "gains"),
                      arr(cap[-1], "kap") - arr(cap[-2], "kap")))
    for off in (0.0, 1.0):                                   # window_test charges 1 structure bit (score_one adds it back)
        for name, gn, kp in cands:
            if abs(float(gn[test_s].sum()) + off - tot) <= 1e-6 * max(1.0, abs(tot)):
                g = np.where(test_s, gn, 0.0)
                return {"family": fam, "factor": factor, "heldout_bits": float(tot), "match": f"{name}+{off:g}",
                        "gain": g, "kap": np.where(test_s, kp, 0.0), "n_fits": len(cap)}
    raise AssertionError(f"{fam}: no captured fit reproduces score_one total {tot} ({len(cap)} fits)")


def clockret_confirm(s, grids, prog, conf, n_null, seed, seq_a=None):
    """Confirm-window gain of ONE CLOCK-RET program over its rival columns (the family_clock_return.heldout_bits model) and
    a placebo null: the same program bars circularly shifted by u bars, u never within 12 bars of a multiple of a day
    (the rubric's non-weekday placebo). Returns (G, p, factor)."""
    from . import family_clock_return
    from . import fitting
    blk = np.where(s["presample"], -1, s["block"] - s["block"][~s["presample"]].min()).astype(np.int64)
    tod = np.asarray(s["tod"], np.int64)
    sgn = {T: family_clock_return.trailing_sign(s["r"], T) for T in family_clock_return.TS}
    fac = "f" if prog["kernel"] == "FLOW" else "r"
    z = np.asarray(grids[fac]["z"], float)
    nu = np.where(np.isfinite(grids[fac]["nu"]), grids[fac]["nu"], 5.0)
    n = z.size
    idx = np.flatnonzero(np.isfinite(z) & (blk >= 0))
    rc = family_clock_return.rival_cols(s, idx)
    bars, vals = family_clock_return.program_cols(prog, sgn, tod, n)
    base = fitting.fit(z, nu, blk, loc_cols=rc, loc_signs=[0] * len(rc)).bar_gains(n)

    def g_of(b):
        o = np.argsort(b)
        full = fitting.fit(z, nu, blk, loc_cols=rc + [(b[o], vals[o])], loc_signs=[0] * (len(rc) + 1)).bar_gains(n)
        return float((full - base)[conf].sum())
    G = g_of(bars)
    rng = np.random.default_rng(seed)
    day, nulls = 288, []
    K = None if seq_a is None else int(math.floor(seq_a * (n_null + 1) - 1 + 1e-12))   # sequential stop
    if K is not None and not G > 0:
        return G, 1.0, fac
    while len(nulls) < n_null:
        u = int(rng.integers(day, n - day))
        if min(u % day, day - u % day) <= 12:
            continue
        nulls.append(g_of((bars + u) % n))
        if K is not None and sum(v >= G for v in nulls) > K:
            break
    nm = np.asarray(nulls)
    return G, float((1 + np.sum(nm >= G)) / (1 + nm.size)), fac


def _episodes(s, grids, x):
    """ episode bars of a program (None when the family has no episode function)."""
    fam = x["family"]
    try:
        if fam == "CLOCK-SIGNED":
            from . import family_clock_signed
            return np.unique(family_clock_signed.episode_bars(s, x["program"]))
        if fam == "DATED":
            from . import family_dated
            return np.unique(family_dated.episode_bars(s, x["program"]))
        if fam == "OOV":
            from . import family_oov
            return np.asarray(family_oov.episode_bars(s, x["program"]), np.int64)
        if fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC", "PERIODIC", "STATE-X"):
            from . import episodes
            xx = dict(x, family="CLOCK-LOC" if fam == "CLOCK-FLOC" else fam)
            return np.asarray(episodes.episode_bars(s, grids, xx), np.int64)
    except Exception:                                  # noqa: BLE001 - no episodes -> no dedupe for this program
        return None
    return None


def s2_search_confirm(ptr, cfg, td):
    """S2: search on the first 2/3 of the TRAIN file, confirm on its last 1/3. A candidate is kept only if its
    confirm-window gain > 0 AND its null test there passes (p <= alpha / n_candidates). Families without a confirm
    null test (CLOCK-RET, FLOW-STATE, others) cannot pass - counted separately."""
    sd = pathlib.Path(td) / "s2"
    sd.mkdir(exist_ok=True)
    psearch, cut2 = worlds.train_file(ptr, str(sd))
    res = pipeline.run_world(psearch, dict(cfg, oov_stage="s2") if cfg.get("oov") else cfg)
    old = list(res.get("accepted", []))
    s_tr, g_tr = worlds._full(ptr, res["B_star"])
    conf = np.asarray(pd.to_datetime(s_tr["ts"], utc=True) >= pd.Timestamp(cut2))
    a = float(cfg["alpha"]) / max(1, len(old))
    from . import confirm_sequential
    from . import sequential_null
    n_null = sequential_null.n_max(a)
    confirm_sequential.SEQ_ALPHA = a
    cix = np.flatnonzero(conf)
    h1 = np.zeros(conf.size, bool)
    h2 = np.zeros(conf.size, bool)
    if cix.size:
        h1[cix[: cix.size // 2]] = True
        h2[cix[cix.size // 2:]] = True

    def halves(x, i):
        """(G_h1, G_h2) of one candidate on the two halves of the confirm window (its family's own model)."""
        fam = x["family"]
        if fam == "CLOCK-SIGNED":
            from . import family_clock_signed
            g = family_clock_signed.heldout_gains(s_tr, g_tr, x["program"], len(s_tr["ts"]))
            return float(g[h1].sum()), float(g[h2].sum())
        if fam == "CLOCK-RET":
            return tuple(float(clockret_confirm(s_tr, g_tr, x["program"], h, 0, 7000 + i)[0]) for h in (h1, h2))
        return tuple(confirm_sequential.window_test(s_tr, g_tr, x, h, n_null=0, seed=7000 + i)["G_window"] for h in (h1, h2))
    kept, log = [], []
    oov_keep = []
    for i, x in enumerate(old):
        fam = x["family"]
        if fam == "OOV":                               # verified by its calibrated out-of-sample gate
            oov_keep.append(x)
            log.append({"family": fam, "G_confirm": None, "p_confirm": None, "kept": True,
                        "note": "verified by the calibrated out-of-sample proposer gate"})
            continue
        if fam == "CLOCK-RET":                         # confirm null for CLOCK-RET (placebo shifts)
            G, p, fac = clockret_confirm(s_tr, g_tr, x["program"], conf, n_null, 7000 + i, a)
            ok = G > 0 and p <= a
            log.append({"family": fam, "factor": fac, "G_confirm": G, "p_confirm": p, "kept": bool(ok),
                        "null": "circular shifts of the program bars, never within 12 bars of a whole day"})
        elif fam in ("CLOCK-LOC", "CLOCK-VOL", "CLOCK-FLOC", "PERIODIC", "STATE-X", "CROSS", "XLVL", "LIN", "DATED"):
            t = confirm_sequential.window_test(s_tr, g_tr, x, conf, n_null=n_null, seed=7000 + i)
            ok = t["G_window"] is not None and t["G_window"] > 0 and t["p"] is not None and t["p"] <= a
            log.append({"family": fam, "G_confirm": t["G_window"], "p_confirm": t["p"], "kept": bool(ok),
                        "n_null_drawn": t.get("n_null")})
        else:
            ok = False
            log.append({"family": fam, "kept": False, "note": "no confirm null test for this family"})
        if ok:
            hh = halves(x, i)
            ok = all(v is not None and v > 0 for v in hh)
            log[-1]["G_halves"] = hh
            log[-1]["kept"] = bool(ok)
        if ok:
            kept.append(x)
    kept += oov_keep
    from . import family_clock_signed
    blk_tr = np.where(s_tr["presample"], -1,           # accepted on its own sequential whole-day-shift null
                      s_tr["block"] - s_tr["block"][~s_tr["presample"]].min()).astype(np.int64)
    zr = np.asarray(g_tr["r"]["z"], float)
    cs = family_clock_signed.clocksigned_family(s_tr, zr, np.asarray(g_tr["r"]["nu"], float), blk_tr, np.isfinite(zr), cfg,
                               zf=np.asarray(g_tr["f"]["z"], float), nuf=np.asarray(g_tr["f"]["nu"], float))
    res.setdefault("families", {})["CLOCK-SIGNED"] = cs
    if cs["accepted"]:                                 # the stability rule also binds CLOCK-SIGNED
        hh = halves({"family": "CLOCK-SIGNED", "program": cs["best"]}, 99)
        cs["G_halves"] = hh
        cs["accepted"] = bool(all(v > 0 for v in hh))
    if cs["accepted"]:
        kept.append({"family": "CLOCK-SIGNED", "program": cs["best"], "G": cs["G_exact"], "p": None})
    order = sorted(range(len(kept)), key=lambda j: -float(kept[j].get("G") or kept[j].get("S") or 0.0))
    kk, eps, dedupe = [], [], []                       # in order of strength, a program whose episodes overlap an
    for j in order:                                    # already kept one by > 50 % is a second description: dropped
        x = kept[j]
        E_ = _episodes(s_tr, g_tr, x)
        ov = max((float(np.isin(E_, e).mean()) for e in eps if E_ is not None and e is not None and E_.size),
                 default=0.0)
        dedupe.append({"family": x["family"], "overlap": ov, "dropped": ov > 0.5})
        if ov <= 0.5:
            kk.append(x)
            eps.append(E_)
    kept = kk
    res["accepted"] = kept
    return res, {"search_end": str(cut2), "old_rule_accepts": len(old), "new_rule_accepts": len(kept), "dedupe": dedupe,
                 "alpha_per_candidate": a, "n_null": n_null, "sequential": True, "candidates": log,
                 "clock_signed_full_train": {k: cs[k] for k in (
                     "alpha_family", "tau", "n_null", "k", "l_struct", "best", "G_screen", "G_exact", "accepted")},
                 "state_signed": None, "stability": True}

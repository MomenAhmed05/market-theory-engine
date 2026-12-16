"""State-matched null for state-triggered actors: SECONDARY, explanatory only.

Question it answers: is the actor's gain tied to the exact trigger TIMES, or would any bar in the same trigger STATE
do as well? For one pooled F_B2 actor (trigger feature, window, side, level; kernel; w_post):
  in-state bars of perp i = valid scored bars where the trigger condition holds (feature beyond the block's past-only
    threshold), whether or not the previous bar crossed;
  observed = the actor's episodes (crossings) as in actors_pool;
  one replicate = for every perp and every calendar quarter, the same number of episode starts as observed, drawn at
    random among that perp-quarter's in-state bars (non-overlapping episodes of length w_post), then the same pooled
    MAP fit and gain as the observed actor;
  p_state = (1 + #{replicate gain >= observed gain}) / (n + 1).
A small p_state says "timing inside the state matters"; a large p_state says "the gain is a property of the state".
It never converts a failed calibration or a failed row into a pass.
"""
import numpy as np

from . import actors_threshold
from . import actors_pooled

KER = {"FLOW+": 0, "FLOW-": 1, "PRICE+": 2, "PRICE-": 3}


def _episodes_from_starts(starts, valid, w_post, n):
    bars, eid = [], []
    for e, s in enumerate(sorted(starts)):
        for t in range(s, min(s + w_post, n)):
            if valid[t]:
                bars.append(t)
                eid.append(e)
    return np.array(bars, np.int64), np.array(eid, np.int64)


def _gain(pc, per_member, kernel):
    parts = {key: [] for key in ("fz", "fv", "fb", "fs", "fe", "rz", "rv", "rb")}
    eoff = 0
    for (c, (bars, eid)) in zip([c for _, c in pc.members], per_member):
        fz, fv, fb, fidx = actors_threshold._collect(bars, c.zf, c.nuf, c.blk)
        rz, rv, rb, _ = actors_threshold._collect(bars, c.zr, c.nur, c.blk)
        for key, v in (("fz", fz), ("fv", fv), ("fb", fb), ("fs", c.sigf[bars[fidx]]), ("fe", eid[fidx] + eoff),
                       ("rz", rz), ("rv", rv), ("rb", rb)):
            parts[key].append(v)
        eoff += int(eid.max()) + 1 if eid.size else 0
    cat = {key: np.concatenate(v) if v else np.zeros(0) for key, v in parts.items()}
    of = np.argsort(cat["fb"], kind="stable")
    orr = np.argsort(cat["rb"], kind="stable")
    g = actors_pooled._pooled_gains(cat["fz"][of], cat["fv"][of], cat["fb"][of].astype(np.int64), cat["fs"][of],
                            cat["fe"][of].astype(np.int64), cat["rz"][orr], cat["rv"][orr],
                            cat["rb"][orr].astype(np.int64), pc.nblk)
    return float(g[KER[kernel]]) - actors_pooled.L_STRUCT_SINGLE


def state_null(pc, actor, n_rep=200, seed=0):
    f, w, sd, k, kernel, wp = actor
    fi = actors_threshold.FEATURES.index(f) * len(actors_threshold.WINDOWS) + actors_threshold.WINDOWS.index(w)
    lvl = k if sd == "upper" else len(actors_pooled.QS) + k
    obs_eps, pools = [], []
    for _, c in pc.members:
        feats, thr = pc._thresholds(c, None)
        thr_b = np.r_[np.nan, thr[fi, :, lvl]]
        bars, eid = actors_threshold.episodes(feats[fi], thr_b, sd == "upper", c.blk, c.valid, wp)
        obs_eps.append((bars, eid))
        th = thr_b[np.clip(c.blk + 1, 0, thr_b.size - 1)]
        x = feats[fi]
        cond = (x > th) if sd == "upper" else (x < th)
        ins = np.flatnonzero(cond & np.isfinite(th) & np.isfinite(x) & c.valid & (c.blk >= 0))
        starts = bars[np.r_[True, eid[1:] != eid[:-1]]] if eid.size else np.zeros(0, np.int64)
        q_ins, q_st = c.blk[ins] // 13, c.blk[starts] // 13
        pools.append((ins, q_ins, q_st))
    obs = _gain(pc, obs_eps, kernel)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_rep):
        per = []
        for (ins, q_ins, q_st), (_, c) in zip(pools, pc.members):
            new = []
            for q in np.unique(q_st):
                need = int(np.sum(q_st == q))
                cand = rng.permutation(ins[q_ins == q])
                taken = []
                for t in cand:                                      # non-overlapping episodes, first come first kept
                    if all(abs(int(t) - u) >= wp for u in taken):
                        taken.append(int(t))
                        if len(taken) == need:
                            break
                new += taken
            per.append(_episodes_from_starts(new, c.valid, wp, c.n))
        reps.append(_gain(pc, per, kernel))
    reps = np.array(reps)
    return {"actor": list(actor), "G_obs": obs, "n_rep": n_rep, "p_state": float((1 + np.sum(reps >= obs)) / (n_rep + 1)),
            "rep_mean": float(reps.mean()), "rep_sd": float(reps.std()), "rep_max": float(reps.max()),
            "n_episodes": int(sum(int(e.max()) + 1 if e.size else 0 for _, e in obs_eps))}

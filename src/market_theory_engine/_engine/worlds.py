"""Run the world pipeline on development worlds and measure held-out performance.
  run   WORLDDIR OUTDIR S NS [n_rot n_ptrig]  pipeline on the FIRST TWO THIRDS of each world (train) -> OUT/<w>.json
  score WORLDDIR OUTDIR                       held-out (last third) bits of the train-found program and of the ORACLE
  summary OUTDIR                              table by world class -> OUT/A1-SUMMARY.json
Held-out bits: the program is fitted PREQUENTIALLY on the whole world (fitting.fit; coefficients of a block use
earlier blocks only), and its per-entry gains on test bars (ts >= the train end) are summed; B* = the train run's B*
type refitted on the whole world. Clock programs: all accepted clock actors in ONE joint fit. Flow-state programs: the
actor's episode columns in the f and r factors. ORACLE (development worlds with known event times only): a location
column on the true event bars with the true sign (flow worlds: in r and f); clock1435: the true REVERSAL column.
Regret = oracle held-out bits - engine held-out bits. Competitor-friendly worlds: any accepted program = a false
acceptance. Development worlds only; test worlds are run once with a fixed configuration."""
import pathlib

WORK = pathlib.Path(__file__).resolve().parents[1]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import actors_daily
from . import background_ladder
from . import actor_columns
from . import fitting
from . import pipeline

TRAIN = 2 / 3


def train_file(src, tmpdir):
    df = pd.read_parquet(src)
    cut = df["ts"].iloc[int(len(df) * TRAIN)]
    cut = pd.Timestamp(cut).normalize()
    p = pathlib.Path(tmpdir) / pathlib.Path(src).name
    df[df["ts"] < cut].to_parquet(p, index=False)
    return p, cut


def _full(world_path, bstar_type):
    s = pipeline.load_world(world_path)
    grids = {}
    for fac in ("r", "f"):
        if bstar_type.get(fac) == "none":                  # factor not coded (no flow column)
            grids[fac] = pipeline.empty_grid(s)
            continue
        m, Fa = pipeline.bstar_member(s, fac, bstar_type[fac])
        grids[fac] = {key: np.asarray(background_ladder.to_grid(m, Fa, key)) for key in ("z", "nu", "mu", "sig")}
    return s, grids


def _test_gain(fr, test_mask):
    return float(fr.gains[test_mask[fr.bars]].sum())


def score_one(world_path, find, truth):
    bt = find["B_star"]
    s, grids = _full(world_path, bt)
    test = np.asarray(s["ts"] >= pd.Timestamp(find["train_end"]))
    base = {k: grids["r"][k] for k in ("z", "nu", "mu", "sig")}
    ctx = actors_daily.DailyContext(s, base, actors_daily.daily_clocks(s))
    out = {"engine_test_bits": 0.0, "oracle_test_bits": None}
    clock_acts = [tuple(x["actor"]) for x in find["accepted"]
                  if x["family"] in ("CLOCK-LOC", "CLOCK-VOL") and "@" not in x["actor"][0]]
    from . import confirm_window
    for x in find["accepted"]:                        # conditional clocks, PERIODIC, STATE-X: one fit each
        if (x["family"] in ("CLOCK-LOC", "CLOCK-VOL") and "@" in x["actor"][0]) or \
                x["family"] in ("PERIODIC", "STATE-X", "XLVL", "LIN", "CROSS", "CLOCK-FLOC"):   # + CLOCK-FLOC
            t = confirm_window.window_test(s, grids, x, test, n_null=0)
            out["engine_test_bits"] += t["G_window"] + 1.0         # gain (window_test charges 1 structure bit)
    if clock_acts:
        loc, sc, sg = [], [], []
        for a in clock_acts:
            for c in actor_columns.daily_candidates(ctx, [a])[0]["cols"]["r"]:
                (loc if c[0] == "loc" else sc).append((c[1], c[2]))
                if c[0] == "loc":
                    sg.append(c[3])
        fr = fitting.fit(ctx.z, ctx.nu, ctx.blk, loc_cols=loc, scale_cols=sc, loc_signs=sg or None)
        out["engine_test_bits"] += _test_gain(fr, test)
    for x in find["accepted"]:                        # clock x sign of trailing return
        if x["family"] == "CLOCK-RET":
            from . import family_clock_return
            out["engine_test_bits"] += family_clock_return.heldout_bits(s, grids, x["program"], test)
    flow = [x for x in find["accepted"] if x["family"] == "FLOW-STATE"]
    if flow:
        bstar = {"f": {k: grids["f"][k] for k in ("z", "nu", "sig")}, "r": {k: grids["r"][k] for k in ("z", "nu")}}
        pipeline._Pool.need_bars = int(find["config"].get("flow_min_hist_days", find["config"]["min_hist_days"])) * 288
        pc = pipeline._Pool([(s["instrument"], s, bstar)])
        pf, _ = pipeline._per_factor(pc, tuple(flow[0]["program"]))
        for fac, (members, signs) in pf.items():
            m = members[0]
            col = m["cols"][0]
            fr = fitting.fit(m["z"], m["nu"], m["blk"], loc_cols=[(col[1], col[2])], loc_signs=[signs[0]])
            out["engine_test_bits"] += _test_gain(fr, np.asarray(test))
    return out


"""Typed program grammar for the clock and state search.

TYPES
  base     f (signed flow), r (return, bp), ar (|return|, bp), p (log price; DRAWDOWN only)
  state    EMA(b, h) | DSUM(b, rho) | WSUM(b, w) for b in f, r, ar; DD(w) on p.   Past-only: value at t uses bars < t.
  trigger  CROSS(state, threshold, side, hyst) with threshold = Q(q) (past-only quantile, blocks < b) or A(a) (absolute,
           bp states only: WSUM(r, .), DD(.)); hyst = 1 re-arms only after the state is back past a / 2 (A only);
           LEVEL(step, refractory) absolute price-level crossing (density <= 2%);
           DAILY / WEEKDAY clocks and PERIOD(P, phase) periodic primitives.
  response LOC(r, +/-), LOC(f, +/-) (+ a sign-free return column), VOL(r) after CROSS; CONT(r) / CONT(rf) after LEVEL
           (sign = the crossing direction); window w.   dense: LIN(state) for signed states (b in f, r; DD).
TYPING RULES: absolute thresholds and hysteresis only on bp states; CONT only after LEVEL; LIN only on signed states;
ill-typed programs cannot be built (enumerators only emit well-typed ones).

CODE LENGTH: L(p) = bits to write p under the typed grammar = log2(#program types incl. library templates) + sum
over slots of log2(#alternatives of that slot); a program matching a library TEMPLATE may be written as
CALL(template) + its holes. Charge(p) = min over encodings of L(p) + log2(P_world), P_world = number of proposals
the world's search screens (computed once per world, charged per accepted program). The library is learned once on
development programs (accepted iff L(library) + L(corpus | library) < L(corpus | grammar)), its cost paid once."""
from __future__ import annotations



# ------------------------------------------------------------------------------------------------ grids (fixed)
BASES = ("f", "r", "ar")
EMA_H = (3, 12, 48, 144, 576)
DSUM_RHO = (0.99, 0.995, 0.999)
WSUM_W = (12, 72, 288, 864, 1440)
DD_W = (288, 864, 2016)
Q_LEVELS = (0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.001)
A_DD = (-100.0, -200.0, -300.0, -400.0, -600.0, -800.0)
A_WSUMR = (100.0, 200.0, 400.0, 800.0)                 # used with side: upper +a, lower -a
SIDES = ("upper", "lower")
CROSS_RESP = ("LOC_r+", "LOC_r-", "LOC_f+", "LOC_f-", "VOL")
CROSS_W = (3, 6, 12, 24, 72, 144)
LEVEL_RESP = ("CONT_r", "CONT_rf")
PROGRAM_TYPES = ("DAILY", "WEEKDAY", "PERIOD", "CROSS", "LEVEL", "DENSE")


# --------------------------------------------------------------------------------------- library templates
# a library template may fix only STRUCTURAL slots; every location / size parameter (state horizon, threshold
# value, step, refractory, clock time, period, phase, window, reversal span) stays a hole: a template must not memorise
# parameters shared between development and test worlds; it abstracts structure.
STRUCTURAL = ("statefam", "thrkind", "side", "hyst", "resp", "kernelkind", "kernel")


# ------------------------------------------------------------------------------------------------
# CLOCK-SIDE GRAMMAR (auto = 'clock'): a clock program = ZONE x WEEKDAY MASK x 5-min SLOT -> TARGET x kernel x w.
#   ZONE    UTC | NY (America/New_York) | LON (Europe/London)   (Tokyo = UTC + 9 h, no DST: its slots ARE UTC slots)
#           local zones tick at the same LOCAL time across DST changes; the background season is chosen among the
#           same zones by prequential code (pipeline.ladder 'A|B@zones'), so a local clock is never tested on a
#           UTC-only season.
#   MASK    all | Mon .. Sun | MonThu | TueThu | MonFri | Wkday | GOTOBI   (UTC zone, as conditional clocks)
#   TARGET  r (PRICE+/-, REVERSAL w) | |r| (VOL) | f (CLOCK-FLOC: the same kernels on the flow factor)
# Code length: the clock menu's flat code log2(#clocks) is redistributed by the type-level library prior over clock
# classes (priors.ScheduleClassPrior) when a corpus is given; the kernel x w part is unchanged (the engine's
# L_STRUCT_SINGLE). CROSS / LEVEL / DENSE are not used by the clock families.
CLOCK_ZONES = ("UTC", "NY", "LON")
CLOCK_MASKS = ("all", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI")
CLOCK_TARGETS = ("r", "|r|", "f")
CLOCK_STATS = {"menus": 0, "clocks": 0, "by_type": {}}


def clock_type(name):
    """'DAILY_..' -> DAILY (UTC, all days); 'NY_..' / 'LON_..' -> LOCAL; 'Mon@..' -> WEEKDAY; 'MonThu@..' etc. ->
    WKSUBSET."""
    if name.startswith("DAILY_"):
        return "DAILY"
    if "@" in name:
        return "WEEKDAY" if name.split("@")[0] in CLOCK_MASKS[1:8] else "WKSUBSET"
    return "LOCAL"


def clock_menu(s, cond_set):
    """The clock menu of one world (search, every null replicate and every confirm use this same list)."""
    from . import actors_daily

    from . import pipeline
    daily = actors_daily.daily_clocks(s)                     # UTC + DST-aware local clocks (duplicates of UTC ticks dropped)
    clocks = daily + pipeline.cond_clocks(s, daily, tuple(cond_set))
    CLOCK_STATS["menus"] += 1
    CLOCK_STATS["clocks"] = len(clocks)
    bt = {}
    for nm, _ in clocks:
        t = clock_type(nm)
        bt[t] = bt.get(t, 0) + 1
    CLOCK_STATS["by_type"] = bt
    return clocks

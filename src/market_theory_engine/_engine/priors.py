"""Library prior over program classes for the world pipeline: accepted programs are abstracted into primitives
(program classes with prior mass) that make the next search cheaper for programs of the same kind.

Two-part structure code of a program (replaces the flat 1 + log2 N_family of a family):
  L(program) = 1 + L(class) + log2(n_instances(class)),
  L(class)   = -log2 P(class),  P(class) = (count(class) + a) / (N_corpus + a * K_classes)  (a = 0.5, Krichevsky-Trofimov),
where a CLASS is the program with its position holes opened (the 'template'): clock families (family, kernel, w_post) -
the clock time is the hole; PERIODIC (kind PRICE / VOL / FLOW, w_post) - period, phase and sign are holes; STATE-X
(state type, side, kernel, w_post) - window / half-life / step and level are holes. With an EMPTY corpus every class has
the same P, so L(program) = 1 + log2(K_classes) + log2(n_instances): EQUAL to the flat 1 + log2(N_family) when all
classes have the same number of instances (clock and periodic families), and a uniform prior over CLASSES otherwise
(STATE-X: types have 2 or 6 instances).
The corpus = accepted programs of earlier runs (development worlds; real-market mechanisms mapped to the same
classes where a class exists). The SAME costs are used on real data and on every null replicate, so each family test
stays calibrated; the library only moves power toward program kinds that recurred."""
import math

import numpy as np



A = 0.5


class ClassPrior:
    """P(class) from a corpus of class keys, per family; costs in bits."""

    def __init__(self, corpus, classes_per_family):
        self.k = classes_per_family                       # {family: number of classes K}
        self.count, self.n = {}, {}
        for c in corpus:
            self.count[c] = self.count.get(c, 0) + 1
            self.n[c[0]] = self.n.get(c[0], 0) + 1

    def class_bits(self, cls):
        fam = cls[0]
        K, N = self.k[fam], self.n.get(fam, 0)
        return -math.log2((self.count.get(cls, 0) + A) / (N + A * K))

    def program_bits(self, cls, n_instances):
        return 1.0 + self.class_bits(cls) + math.log2(max(n_instances, 1))

    def flat_bits(self, fam, n_family):
        return 1.0 + math.log2(n_family)

    def relative_bits(self, cls, flat):
        """ the prior only REDISTRIBUTES the family's flat code among its classes:
        cost = flat + class_bits - log2(K). Under a uniform corpus this is exactly the flat cost; the largest discount
        is log2(K) bits (a class seen in every corpus entry). program_bits (1 + class + log2 instances) is kept for the
        record but must not be compared with a flat code built from a different grammar (the clock flat code is the
        fixed grammar, 22.95 bits)."""
        return flat + self.class_bits(cls) - math.log2(self.k[cls[0]])


# ------------------------------------------------------------------------------------------------
# LIBRARY as a TYPE-LEVEL CODE PRIOR over clock classes. Two classes: DOC (the clock's zone + 5-min slot is within
# +-10 min of an entry of the documented-schedule list, weekday mask compatible) and OTHER. Class probabilities
# are Krichevsky-Trofimov estimates from a corpus of accepted clock programs on development worlds (n_doc + 1/2) /
# (n + 1), so every class stays searchable. A clock's code = -log2 P(class) + log2(#clocks of that class in this
# world's menu); the flat code is log2(#clocks). adj = flat - class code is ADDED to the clock's gain in the search
# AND in every null replicate (pipeline.clock_families adds adj inside ctx.search), so the null sees the same prior.
SCHED_ZONE_UTC_OFFSET = {"TKY": 9 * 60}          # Tokyo has no DST: its entries become fixed UTC slots
_DAY_OK = {"all": None, "Wkday": {"Mon", "Tue", "Wed", "Thu", "Fri", "MonThu", "TueThu", "MonFri", "Wkday", "GOTOBI"},
           "Wed": {"Wed", "MonThu", "TueThu", "Wkday"}, "Fri": {"Fri", "MonFri", "Wkday"}, "GOTOBI": {"GOTOBI"}}


def clock_zone_slot(name):
    """'DAILY_08:30' -> ('UTC', 510, None); 'Mon@08:30' -> ('UTC', 510, 'Mon'); 'NY_10:00' -> ('NY', 600, None)."""
    mask = None
    if "@" in name:
        mask, hhmm = name.split("@")
        zone = "UTC"
    else:
        zone, hhmm = name.split("_", 1)
        zone = "UTC" if zone == "DAILY" else zone
    h, m = hhmm.split(":")
    return zone, int(h) * 60 + int(m), mask


def load_schedules(path):
    import json
    import pathlib
    ent = json.loads(pathlib.Path(path).read_text())["entries"]
    out = []
    for e in ent:
        h, m = e["time"].split(":")
        t = int(h) * 60 + int(m)
        zone = e["zone"]
        if zone in SCHED_ZONE_UTC_OFFSET:
            zone, t = "UTC", (t - SCHED_ZONE_UTC_OFFSET[e["zone"]]) % 1440
        out.append((zone, t, e["days"]))
    return out


def _d10_day_ok(days, mask):
    """ a documented entry on one weekday fits any mask that contains that day; a Mon-Fri entry fits any
    mask made only of weekdays."""
    from . import pipeline
    md = pipeline.mask_days(mask) or set()
    wd = {"Mon", "Tue", "Wed", "Thu", "Fri"}
    if days == "Wkday":
        return bool(md) and md <= wd
    return days in wd and days in md


def is_documented(name, sched, tol=10):
    zone, t, mask = clock_zone_slot(name)
    for z, te, days in sched:
        if z != zone:
            continue
        d = min((t - te) % 1440, (te - t) % 1440)
        if d > tol:
            continue
        ok = _DAY_OK.get(days)
        if ok is None or mask is None or mask in ok:
            return True
        if _d10_day_ok(days, mask):                  # the new subset masks
            return True
    return False


# ------------------------------------------------------------------------------------------------
# TYPE-LEVEL HIERARCHICAL LIBRARY CODE for clock programs, learned from a corpus of accepted programs:
#   L(clock, target) = -log2 P(type) - log2 P(documented | type) + log2 N(type, documented) - log2 P(target)
#   type   DAILY (UTC every day) | LOCAL (NY / LON local time) | WEEKDAY (one day) | WKSUBSET (subsets, gotobi)
#   documented = within +-10 min of a documented schedule entry, weekday mask compatible
#   target r (return kernels incl. VOL) | f (flow-at-clock, CLOCK-FLOC)
# Every level is KT-smoothed ((n + 1/2) / (N + K/2)), so every program stays reachable. adj = log2(N_REF) - L is ADDED to
# the clock statistic in the real search AND in every null draw (pipeline.clock_families); N_REF = the reference clock
# menu (288 UTC daily + 7 x 288 weekday clocks = 2,304), so a clock whose class the corpus supports pays about the
# reference bar or less, and an extension type the corpus never used pays more.
HIER_TYPES = ("DAILY", "LOCAL", "WEEKDAY", "WKSUBSET")


class HierClassPrior:
    def __init__(self, sched_path, corpus):
        self.sched = load_schedules(sched_path)
        tc = corpus.get("type", {})
        n = sum(tc.get(t, 0) for t in HIER_TYPES)
        self.p_type = {t: (tc.get(t, 0) + 0.5) / (n + len(HIER_TYPES) / 2.0) for t in HIER_TYPES}
        self.p_doc = {}
        for t in HIER_TYPES:
            d, o = corpus.get("doc", {}).get(t, [0, 0])
            self.p_doc[t] = (d + 0.5) / (d + o + 1.0)
        rc, fc = corpus.get("target", {}).get("r", 0), corpus.get("target", {}).get("f", 0)
        self.p_target = {"r": (rc + 0.5) / (rc + fc + 1.0), "f": (fc + 0.5) / (rc + fc + 1.0)}
        self.n_ref = float(corpus.get("n_ref", 2304))

    def adj_bits(self, clock_names, target="r"):
        from . import clock_grammar
        typ = [clock_grammar.clock_type(c) for c in clock_names]
        doc = [is_documented(c, self.sched) for c in clock_names]
        cnt = {}
        for t, d in zip(typ, doc, strict=True):
            cnt[(t, d)] = cnt.get((t, d), 0) + 1
        L = np.array([-math.log2(self.p_type[t]) - math.log2(self.p_doc[t] if d else 1.0 - self.p_doc[t]) +
                      math.log2(cnt[(t, d)]) - math.log2(self.p_target[target]) for t, d in zip(typ, doc, strict=True)])
        adj = math.log2(self.n_ref) - L
        meta = {"target": target, "n_clocks": len(clock_names), "p_type": self.p_type, "p_doc": self.p_doc,
                "p_target": self.p_target, "counts": {f"{t}|{'doc' if d else 'other'}": v for (t, d), v in cnt.items()},
                "bits_by_class": {f"{t}|{'doc' if d else 'other'}": float(L[[i for i, (a, b) in enumerate(zip(typ, doc))
                                                                             if a == t and b == d][0]]) for (t, d) in cnt},
                "n_ref_bits": math.log2(self.n_ref)}
        return adj, meta

"""Reachable, sequential family nulls.

With n nulls the smallest p is 1 / (n + 1). Earlier versions used n = 300 / 500 / 600 with alpha_family =
0.002, so FLOW-STATE could never accept and the quantile-tau families sat at the edge of their null. Fix:
N_MAX = ceil(MULT / alpha_family) nulls (p_min <= alpha_family / MULT), with a Besag-Clifford style early stop:
accept needs p = (1 + k) / (1 + N_MAX) <= alpha_family, i.e. k <= K = floor(alpha_family (N_MAX + 1) - 1); as soon
as k > K the family cannot accept and its nulls stop. Noise worlds stop after a few dozen nulls; only candidates
near significance pay the full N_MAX. Decision rule = the p rule; the reported tau is the (K+1)-th largest null
value (observed > tau <=> k <= K), or +inf if stopped early."""
import math

import numpy as np

MULT = 4
# Optional tail mode: TAIL = {'n0': 300, 'frac': 0.1} stops the null after n0 rounds and decides with a
# GENERALISED-PARETO tail p-value: exceedances of the nulls over their (1 - frac) quantile u are fitted with a
# GPD (scipy genpareto, location 0) and p = frac * P(GPD > obs - u) (empirical p when obs <= u). Milestones and
# irreversible steps run the full N_MAX rounds (TAIL = None). LAST[family] keeps the decision record for checks.
TAIL = None
LAST = {}


def gpd_tau(nulls, a_f, frac):
    """The statistic value whose GPD tail p equals alpha_family (u + GPD quantile); obs > tau <=> tail p < a_f."""
    from scipy.stats import genpareto
    x = np.sort(np.asarray(nulls, float))
    u = float(np.quantile(x, 1.0 - frac))
    exc = x[x > u] - u
    if exc.size < 10 or np.ptp(exc) <= 0 or a_f >= frac:
        return float("inf")                 # degenerate tail: no tail decision (conservative: no accept)
    c, _, scale = genpareto.fit(exc, floc=0.0)
    return float(u + genpareto.isf(a_f / frac, c, loc=0.0, scale=scale))


def gpd_p(nulls, obs, frac):
    from scipy.stats import genpareto
    x = np.sort(np.asarray(nulls, float))
    m = x.size
    if not np.isfinite(obs):
        return 1.0
    u = float(np.quantile(x, 1.0 - frac))
    if obs <= u:
        return (1 + int(np.sum(x >= obs))) / (1 + m)
    exc = x[x > u] - u
    if exc.size < 10 or np.ptp(exc) <= 0:
        return (1 + int(np.sum(x >= obs))) / (1 + m)
    c, _, scale = genpareto.fit(exc, floc=0.0)
    return float(frac * genpareto.sf(obs - u, c, loc=0.0, scale=scale))


def n_max(a_f, mult=MULT):
    return int(math.ceil(mult / a_f))


def k_allowed(a_f, n):
    return int(math.floor(a_f * (n + 1) - 1 + 1e-12))


def run(obs, draw, a_f, n=None, need_positive=False):
    """obs: {family: observed statistic}; draw(j) -> {family: null statistic of replicate j}.
    need_positive: the family can accept only if its observed statistic is > 0, so a family with obs <= 0 draws no
    null at all (exact shortcut: the decision cannot change; it saves the full null on worlds where the null is
    miscalibrated but the observed statistic is negative anyway).
    Returns ({family: np.array of null values drawn}, {family: tau}, {family: k}, n_drawn, n_planned)."""
    n = n or n_max(a_f)
    K = k_allowed(a_f, n)
    n_full = n
    if TAIL is not None:                      # tail mode: stop at n0 rounds, decide with the GPD tail p-value
        n = min(n, int(TAIL["n0"]))
    vals = {f: [] for f in obs}
    k = {f: (K + 1 if need_positive and not obs[f] > 0 else 0) for f in obs}
    drawn = 0
    import sys
    import time
    t0 = time.time()
    while drawn < n and not all(k[f] > K for f in obs):
        d = draw(drawn)
        drawn += 1
        if drawn in (1, 10, 100) or drawn % 500 == 0:   # progress on stderr
            print(f"[seqnull] {list(obs)} drawn {drawn}/{n} k {k} obs {[round(float(v), 2) for v in obs.values()]} "
                  f"{time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        for f in obs:
            vals[f].append(float(d[f]))
            if k[f] <= K:
                k[f] += int(d[f] >= obs[f])
    # a family that did not stop has all n nulls (nulls end early only when EVERY family has k > K)
    tau = {}
    for f in obs:
        if TAIL is not None and n < n_full:
            if k[f] > K:
                tau[f], p = float("inf"), None
            else:                             # tau is a THRESHOLD, not a value just below the observation:
                p = gpd_p(vals[f], obs[f], float(TAIL["frac"]))   # the clock / periodic step-down compares its
                tau[f] = gpd_tau(vals[f], a_f, float(TAIL["frac"]))  # later steps with the same tau
            LAST[f] = {"mode": "gpd", "n0": n, "k": k[f], "p_tail": p, "accept_p": tau[f] < float("inf")}
        else:
            tau[f] = float("inf") if k[f] > K else float(np.sort(np.asarray(vals[f]))[::-1][K])
            LAST[f] = {"mode": "full", "n": n, "k": k[f]}
    return {f: np.asarray(v) for f, v in vals.items()}, tau, k, drawn, n_full


def p_value(k, n):
    return (1 + k) / (1 + n)

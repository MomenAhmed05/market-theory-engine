"""All text that the commands print. One style: a label, a value, no sentences that repeat, no hidden notes.

The full numbers are in the JSON files; the words used here are explained in ``mte --help``.
"""

from __future__ import annotations

import pathlib
import re
import textwrap

import numpy as np

GLOSSARY = """words in the reports:
  p            chance of a result this strong in scrambled copies of the same data
  unseen       result on the last third of the data, which the search did not use
  late entry   share of the profit that is left when the trade starts one bar later
  echo         a true statement about the data that a stronger rule already explains: the same edge, not one more to trade
  checked      how often this data set was checked on this computer (MTE_CHECKS=off: do not count)
  coverage     rows of the file, rows not used, and bars missing against the normal week of this market
  limit        size of a pattern that the search finds in 80% of cases with this history (--power measures it in your file)
  TRADEABLE    profit after costs holds in every test; UNDETERMINED: not proven, not excluded
  bp           0.01%

research software, not investment advice"""


def when(t) -> str:
    """Date alone at midnight, else date and minute (UTC)."""
    s = str(t)
    if ":" not in s:
        return s
    s = re.sub(r"(:\d\d)?(\.\d+)?(\+00:00|Z)?$", "", s) if re.search(r":\d\d:\d\d", s) else s
    return re.sub(r"[ T]00:00$", "", s)


def row(label: str, value: str) -> str:
    return f"{label:<11}{value}"


def out_dir(path) -> pathlib.Path:
    """The folder for the results, made before the work starts."""
    p = pathlib.Path(path)
    if p.exists() and not p.is_dir():
        raise ValueError(f"output {p} is a file; give a folder")
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_file(path, kinds: tuple = ()) -> pathlib.Path:
    """The file for the result; wrong names are found before the work starts."""
    p = pathlib.Path(path)
    if p.is_dir():
        raise ValueError(f"output {p} is a folder; give a file name")
    if kinds and p.suffix.lower() not in kinds:
        raise ValueError(f"output {p.name}: the name must end in {' or '.join(kinds)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def bar_name(minutes) -> str:
    m = float(minutes or 0)
    if m >= 1440:
        d = m / 1440
        return "daily" if d < 2 else "weekly" if d == 7 else "monthly" if 28 <= d <= 31 else f"{d:g}-day"
    return "" if m <= 0 else (f"{m / 60:g}-hour" if m % 60 == 0 else f"{m:g}-minute")


def small(p) -> str:
    """A p value; zero only means "smaller than this test can show"."""
    return "-" if p is None else ("< 1e-06" if p < 1e-6 else f"{p:.2g}")


def coverage(c: dict) -> str:
    """Rows read, rows not used and gaps, in one line."""
    some = lambda n, one, more=None: f"{n:,} {one if n == 1 else (more or one + 's')}"
    out = [some(c["rows_read"], "row") + " read"]
    if c["repeated_times"]:
        out.append(some(c["repeated_times"], "repeated time") + " dropped")
    if c["without_price"]:
        out.append(f"{c['without_price']:,} without a price")
    if "missing_bars" in c:
        d, b = c["empty_days"], c["missing_bars"]
        if d:
            out.append(some(d, "trading day") + " without bars (holidays count)")
        if b:
            out.append(f"{some(b, 'bar')} missing on other days ({100 * b / (c['bars'] + b):.2g}%)")
        if not d and not b:
            out.append("no gaps")
    return ", ".join(out)


def head(command: str, name: str, meta: dict, search_end=None) -> list[str]:
    from . import __version__

    out = [f"mte {__version__} {command} | {name}", ""]
    if meta.get("start"):
        what = " ".join(x for x in (f"{meta.get('n_bars', 0):,}", bar_name(meta.get("bar_minutes")), "bars") if x)
        out.append(row("data", f"{when(meta['start'])} .. {when(meta.get('end'))}, {what}"))
    if meta.get("coverage"):
        out.append(row("coverage", coverage(meta["coverage"])))
    notes = list(meta.get("notes") or [])
    out += [row("note", x) for x in notes[:8]] + ([row("", f"and {len(notes) - 8} more notes (JSON)")] if len(notes) > 8 else [])
    if search_end:
        out.append(row("test", f"search to {when(search_end)}, confirm on the unseen rest"))
    return out


def _split(pattern: str) -> tuple[str, str]:
    """(rule, late entry) from a verdict sentence."""
    a, _, b = pattern.partition(". WARNING: entered one bar later, ")
    return a, (f"late entry {b.split('%')[0]}%, needs the first bar" if b else "")


def distinct(rows: list[dict]) -> list[tuple[int, dict, int]]:
    """(place of the strongest, row, number of variants) for each different rule text. Echoes of a stronger rule and rules
    that are not in the returns are not listed."""
    seen: dict[str, list[int]] = {}
    for i, x in enumerate(rows):
        if x.get("echo_of") is not None or x.get("forecast_only"):
            continue
        seen.setdefault(_split(x["pattern"])[0], []).append(i)
    best = [(max(same, key=lambda j: rows[j]["gain_bits_unseen"] or 0.0), len(same)) for same in seen.values()]
    return [(i, rows[i], n) for i, n in best]


def holds(x: dict) -> bool:
    """False: a rule on an own column that is not rare enough any more when all tries with own columns are counted."""
    return bool((x.get("counted") or {}).get("holds_after_counting", True))


def how_many(rows: list[dict]) -> str:
    rules = distinct(rows)
    good, n = [holds(x) for _, x, _ in rules], sum(len(echoes(rows, i)) for i, _, _ in rules)
    return (f"{sum(good) or 'none'} confirmed" + (f", {good.count(False)} not confirmed after counting your tries" if False in good else "")
            + (f", and {n} echo{'es' if n > 1 else ''} of {'them' if len(rules) > 1 else 'it'}: not separate patterns" if n else ""))


def echoes(rows: list[dict], main: int) -> list[str]:
    """The echoes of the rule at place ``main`` (or of another variant with the same text), one sentence each."""
    text = lambda x: _split(x["pattern"])[0]
    out: dict[str, float] = {}
    for x in rows:
        if x.get("echo_of") is not None and text(rows[x["echo_of"]]) == text(rows[main]) and text(x) != text(rows[main]):
            out[text(x)] = max(out.get(text(x), 0.0), x.get("share_left") or 0.0)
    return [f"{k} ({100 * v:.0f}% of its strength is its own)" for k, v in out.items()]


def set_aside(rows: list[dict]) -> list[str]:
    """Rules against the forecast only: the price itself does not move this way."""
    return list(dict.fromkeys(_split(x["pattern"])[0] for x in rows if x.get("forecast_only")))


def trade_text(t: dict, cost_bp) -> str:
    c = f"{float(cost_bp if cost_bp is not None else t.get('cost_bp') or 0):g} bp cost"
    if not t.get("computable"):
        return f"{c}: {t.get('reason') or 'not possible for this kind of rule'}"
    if t.get("verdict") == "NOT ASSESSED":
        return f"{c}: NOT ASSESSED, {t['reason']}" if t.get("holdout_from") and t.get("reason") else ""
    if not t.get("n_firings"):
        return f"{c}: {t.get('verdict')}, no trades in the test window"
    lo, hi = t["interval_bp"]
    if lo is None:
        return f"{c}: {t['verdict']}, net {t['net_bp']:.2f} bp per trade, {t['n_firings']} trades, too few trades for a range"
    return f"{c}: {t['verdict']}, net {t['net_bp']:.2f} [{lo:.2f}, {hi:.2f}] bp per trade, {t['n_firings']} trades, break-even {t['break_even_bp']:.2f} bp{big_moves(t)}"


def date_text(d: dict) -> str:
    p = d.get("p_adjusted", d.get("p"))
    if d.get("strength_changed"):
        return f"no start or stop, but its strength changed about {when(d.get('date'))} (p {small(p)})"
    if not d.get("declared"):
        return f"no start or stop found (p {small(p)})"
    ci = d.get("ci90_days")
    more = f", 90% CI days {ci[0]} to {ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
    return f"{d.get('direction')} on {when(d.get('date'))} (p {small(p)}{more})"


def any_time(bp) -> str:
    """The profit of the same trade at a random time in the same window: a rising market pays every buyer."""
    return "" if bp is None else f" (the same trade at any time: {bp:+.1f})"


def big_moves(x: dict) -> str:
    n = x.get("big_move_trades")
    return f"; WARNING: {n:,} of these trades {'holds' if n == 1 else 'hold'} a move above 50% in one bar, check the prices" if n else ""


def unseen(x: dict) -> str:
    if x["bp_unseen"] is not None:
        return f"unseen {x['bp_unseen']:+.1f} bp per trade before costs{any_time(x['bp_any_time'])}, {x['trades_unseen']:,} trades{big_moves(x)}"
    return f"unseen +{x['gain_bits_unseen']:.1f} bits" if x["gain_bits_unseen"] is not None else ""


def leaks(res: dict) -> list[str]:
    """Own columns that may know the future, one sentence each."""
    from .leaks import sentences

    return sentences(res["hygiene"]) if res.get("hygiene") else []


def limits(res: dict, cost_bp=None) -> list[str]:
    """What the search could have missed in this file, from patterns planted in copies of it."""
    from .power import days_needed

    d = res.get("detection_limit")
    if not d:
        return []
    hold = d["hold_minutes"]
    held = "one bar" if hold >= 60 else f"{hold:g} minutes"
    out = []
    for k in d["kinds"]:
        if not k["reached"]:
            out.append(f"{k['pattern']}: not found at any size, {k['days']} such days are too few")
            continue
        text = f"{k['pattern']}, held {held}: found in 80% of tests from {k['bp']:.3g} [{k['low']:.3g}, {k['high']:.3g}] bp per trade"
        need = days_needed(k["bp"], float(cost_bp or 0), d["days"])
        out.append(text + (f"; about {need:,} days of data are needed to see patterns as small as your cost of {float(cost_bp):g} bp" if need else ""))
    return out


def patterns(res: dict, trade: list | None = None, cost_bp=None, holdout: dict | None = None, dates: list | None = None) -> list[str]:
    """The list of confirmed rules, or the detection limit when there is none."""
    from .check import verdicts

    v = verdicts(res)
    rules = distinct(v)
    out = ["", f"PATTERNS   {how_many(v)}"]
    out += [row("  WARNING" if j == 0 else "", y) for x in leaks(res) for j, y in enumerate(textwrap.wrap(x, 100))]
    for k, (i, x, n) in enumerate(rules, 1):
        rule, late = _split(x["pattern"])
        facts = [f"p {small(x['p_null'])}" if x["p_null"] is not None else (f"p {x['p_null_text']}" if x["p_null_text"] else ""), unseen(x),
                 late, f"{n} variants" if n > 1 else ""]
        out += [f"  {k}  {rule}", "     " + " | ".join(f for f in facts if f)]
        if x.get("counted"):
            c = x["counted"]
            out.append(f"     search number {c['tries']} with other own columns on these prices: p {small(c['p_counted'])} after counting them"
                       + ("" if c["holds_after_counting"] else ", NOT confirmed (so many tries find such a rule by luck)"))
        if dates is not None and i < len(dates) and isinstance(dates[i], dict):
            out.append("     " + date_text(dates[i]))
        if trade is not None and i < len(trade) and trade_text(trade[i], cost_bp):
            out.append("     " + trade_text(trade[i], cost_bp))
        more = echoes(v, i)
        out += [f"     echo: {e}" for e in more[:4]] + ([f"     and {len(more) - 4} more echoes (JSON)"] if len(more) > 4 else [])
    no = set_aside(v)
    if no:
        out.append(row("  set aside", f"{len(no)} rule{'s' if len(no) > 1 else ''} true only against the forecast; the price itself does not move this way, so do not trade {'them' if len(no) > 1 else 'it'}:"))
        out += [f"     {x}" for x in no[:4]] + ([f"     and {len(no) - 4} more (JSON)"] if len(no) > 4 else [])
    if not v:
        z = res.get("smallest_visible")
        if z and not res.get("detection_limit"):
            out.append(row("  limit", f"weekday effect {z['one_weekday_bp']:.0f} bp, every-second-day rule {z['every_second_day_bp']:.0f} bp (daily sd {z['normal_day_bp']:.0f} bp)"))
        out += [f"  {d.get('program_desc')}: {date_text(d)}" for d in dates or [] if isinstance(d, dict) and d.get("declared")]
    out += [row("  limit" if i == 0 else "", x) for i, x in enumerate(limits(res, cost_bp))]
    if trade is not None:
        if holdout is not None:
            out.append(row("  holdout", f"{when(str(holdout['from'])[:10])} .. {when(str(holdout['to'])[:10])}, {holdout['bars']:,} bars, not used by the search"))
        elif v:
            out.append(row("  cost", "not tested for single patterns; add --holdout-days N to keep the last N days for it"))
        from .repeat import text

        out += [row("  " + a if a else "", b) for a, b in text(res.get("checks"), trade, holdout)]
    return out


def risk(fc) -> list[str]:
    """The newest forecast and the average."""
    if fc is None or not len(fc):
        return []
    f = fc[np.isfinite(fc["sigma_bp"])]
    if not len(f):
        return ["", "RISK       no bar could be forecast"]
    from scipy.stats import t as student

    a = f.iloc[-1]
    nu, mu = float(a["dof"]), float(a.get("mu_bp", 0.0) or 0.0)
    if not np.nanmax(sd := np.sqrt(f["var_bp2"].to_numpy(dtype=float)) if "var_bp2" in f else f["sigma_bp"].to_numpy(dtype=float)) > 0.005:
        return ["", "RISK       none, the price does not move"]
    q = float(student.ppf(0.975, max(nu, 1.0)) * a["sigma_bp"])
    return ["", f"RISK       {len(f):,} bars forecast from the past only",
            row("  newest", f"{when(a['ts'])}: sd {sd[-1]:.0f} bp, 95% range {mu - q:+.0f} .. {mu + q:+.0f} bp" if sd[-1] >= 10
                else f"{when(a['ts'])}: sd {sd[-1]:.1f} bp, 95% range {round(mu - q, 1) + 0.0:+.1f} .. {round(mu + q, 1) + 0.0:+.1f} bp"),
            row("  average", f"sd {np.nanmean(sd):.1f} bp, tail dof {f['dof'].median():.1f}")]


def panel(res: dict, best: dict) -> list[str]:
    d = best.get("unwind_minus_shock")
    out = ["", f"FORCED SELLER   {'found' if res.get('detected') else 'not found'}"]
    clear = (best.get("unwind_bits") or 0.0) > 0                      # a faint push can be noise: do not call it a push
    if clear and best.get("detected") and res.get("reversion_filter") and not res.get("detected"):
        n = best.get("n_days")
        out.append(row("  why not", f"a push over {n} day{'' if n == 1 else 's'} is there, but the price does not come back clearly: more like news"))
    return out + ([row("  best fit", f"{best.get('n_days')} days" + (f", unwind minus shock {d:.2f}" if isinstance(d, (int, float)) else ""))] if best else [])


def saved(paths) -> str:
    p = [pathlib.Path(str(x)) for x in paths]
    folder = p[0].parent
    return "\n" + row("saved", (f"{folder}: " if str(folder) not in ("", ".") else "") + ", ".join(x.name for x in p))

"""All text that the commands print. One style: a label, a value, no sentences that repeat, no hidden notes.

The full numbers are in the JSON files; the words used here are explained in ``mte --help``.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np

GLOSSARY = """words in the reports:
  p            chance of a result this strong in scrambled copies of the same data
  unseen       result on the last third of the data, which the search did not use
  late entry   share of the profit that is left when the trade starts one bar later
  limit        size of a pattern that the search finds in 80% of cases with this history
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


def head(command: str, name: str, meta: dict, search_end=None) -> list[str]:
    from . import __version__

    out = [f"mte {__version__} {command} | {name}", ""]
    if meta.get("start"):
        what = " ".join(x for x in (f"{meta.get('n_bars', 0):,}", bar_name(meta.get("bar_minutes")), "bars") if x)
        out.append(row("data", f"{when(meta['start'])} .. {when(meta.get('end'))}, {what}"))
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
    """(place of the strongest, row, number of variants) for each different rule text."""
    seen: dict[str, list[int]] = {}
    for i, x in enumerate(rows):
        seen.setdefault(_split(x["pattern"])[0], []).append(i)
    best = [(max(same, key=lambda j: rows[j]["gain_bits_unseen"] or 0.0), len(same)) for same in seen.values()]
    return [(i, rows[i], n) for i, n in best]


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
    return f"{c}: {t['verdict']}, net {t['net_bp']:.2f} [{lo:.2f}, {hi:.2f}] bp per trade, {t['n_firings']} trades, break-even {t['break_even_bp']:.2f} bp"


def date_text(d: dict) -> str:
    if not d.get("declared"):
        return f"no start or stop found (p {small(d.get('p'))})"
    ci = d.get("ci90_days")
    more = f", 90% CI days {ci[0]} to {ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
    return f"{d.get('direction')} on {when(d.get('date'))} (p {small(d.get('p'))}{more})"


def any_time(bp) -> str:
    """The profit of the same trade at a random time in the same window: a rising market pays every buyer."""
    return "" if bp is None else f" (the same trade at any time: {bp:+.1f})"


def unseen(x: dict) -> str:
    if x["bp_unseen"] is not None:
        return f"unseen {x['bp_unseen']:+.1f} bp per trade before costs{any_time(x['bp_any_time'])}, {x['trades_unseen']:,} trades"
    return f"unseen +{x['gain_bits_unseen']:.1f} bits" if x["gain_bits_unseen"] is not None else ""


def patterns(res: dict, trade: list | None = None, cost_bp=None, holdout: dict | None = None, dates: list | None = None) -> list[str]:
    """The list of confirmed rules, or the detection limit when there is none."""
    from .check import verdicts

    v = verdicts(res)
    rules = distinct(v)
    out = ["", f"PATTERNS   {len(rules) or 'none'} confirmed"]
    for k, (i, x, n) in enumerate(rules, 1):
        rule, late = _split(x["pattern"])
        facts = [f"p {small(x['p_null'])}" if x["p_null"] is not None else (f"p {x['p_null_text']}" if x["p_null_text"] else ""), unseen(x),
                 late, f"{n} variants" if n > 1 else ""]
        out += [f"  {k}  {rule}", "     " + " | ".join(f for f in facts if f)]
        if dates is not None and i < len(dates) and isinstance(dates[i], dict):
            out.append("     " + date_text(dates[i]))
        if trade is not None and i < len(trade) and trade_text(trade[i], cost_bp):
            out.append("     " + trade_text(trade[i], cost_bp))
    if not v:
        z = res.get("smallest_visible")
        if z:
            out.append(row("  limit", f"weekday effect {z['one_weekday_bp']:.0f} bp, every-second-day rule {z['every_second_day_bp']:.0f} bp (daily sd {z['normal_day_bp']:.0f} bp)"))
        out += [f"  {d.get('program_desc')}: {date_text(d)}" for d in dates or [] if isinstance(d, dict) and d.get("declared")]
    if trade is not None:
        if holdout is not None:
            out.append(row("  holdout", f"{when(str(holdout['from'])[:10])} .. {when(str(holdout['to'])[:10])}, {holdout['bars']:,} bars, not used by the search"))
        elif v:
            out.append(row("  cost", "not tested for single patterns; add --holdout-days N to keep the last N days for it"))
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

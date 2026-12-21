"""Self-contained Markdown and HTML audit reports for Market Theory Engine v1.3.

Zero external CDN dependencies (renders cleanly offline). Reports every number honestly alongside
null p-values, unseen-part gains, break-date 90% CIs, fresh-holdout tradeable CIs, and caveats.
"""
from __future__ import annotations

import html
import pathlib

import numpy as np


def _fmt(v, digits: int = 2, fallback: str = "-") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return fallback


def _fmt_p(v) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
        return f"{v:.4g}"
    return "-"


def _mechanism_rows(res: dict, dates: list | None = None, trade: list | None = None) -> list[dict]:
    from .check import verdicts

    rows = []
    vs = verdicts(res)
    for i, v in enumerate(vs):
        d = dates[i] if (dates and i < len(dates) and isinstance(dates[i], dict)) else None
        t = trade[i] if (trade and i < len(trade) and isinstance(trade[i], dict)) else None
        date_str = "-"
        if d:
            if d.get("declared"):
                ci = d.get("ci90_days")
                ci_txt = f" (CI {ci[0]}..{ci[1]}d)" if isinstance(ci, list) and len(ci) == 2 else ""
                date_str = f"{d.get('direction', 'break')} {d.get('date', '?')}{ci_txt}, p={_fmt_p(d.get('p'))}"
            else:
                date_str = f"no break (p={_fmt_p(d.get('p'))})"
        trade_str = "-"
        if t:
            if not t.get("computable"):
                trade_str = t.get("reason") or "not computable"
            elif t.get("verdict") == "NOT ASSESSED":
                trade_str = "NOT ASSESSED (no fresh holdout)"
            elif not t.get("n_firings"):
                trade_str = f"{t.get('verdict')} (n=0)"
            else:
                lo, hi = t.get("interval_bp") or [None, None]
                trade_str = (
                    f"{t.get('verdict')} (net {_fmt(t.get('net_bp'))} bp, "
                    f"CI {_fmt(lo)}..{_fmt(hi)}, n={t.get('n_firings')})"
                )
        rows.append({
            "family": v["family"],
            "pattern": v["pattern"],
            "search_bits": _fmt(v["gain_bits_search"]),
            "unseen_bits": _fmt(v["gain_bits_unseen"]),
            "p_null": v["p_null_text"] or "-",
            "break_date": date_str,
            "tradeable": trade_str,
        })
    return rows


def render_markdown(
    name: str,
    res: dict,
    fc=None,
    dates: list | None = None,
    trade: list | None = None,
    panel: dict | None = None,
    holdout: dict | None = None,
) -> str:
    """Render an audit-grade Markdown report for one scan result."""
    meta = res.get("world_meta") or {}
    ver = res.get("engine_version", "1.3.0")
    acc = res.get("accepted") or []
    status = f"PASSED ({len(acc)})" if acc else "NOT SHOWN"
    lines = [
        f"# Market Theory Engine {ver} - Audit Report: {name}",
        "",
        f"**Verdict:** {status}",
        "",
        "## Window & Data",
        f"- **Range:** {meta.get('start', '?')} .. {meta.get('end', '?')}",
        f"- **Span:** {meta.get('days', '?')} days, {meta.get('n_bars', 0):,} bars",
        f"- **Search / Unseen Split:** search first 2/3, confirm last 1/3 (from `{res.get('search_end', '?')}`)",
    ]
    if holdout:
        lines.append(
            f"- **Fresh Tradeable Holdout:** {holdout.get('days')} days "
            f"({str(holdout.get('from', ''))[:10]} .. {str(holdout.get('to', ''))[:10]}, "
            f"{holdout.get('bars', 0):,} bars unseen by the scan)"
        )
    bs = res.get("B_star") or {}
    if bs:
        lines.append("- **Selected Baseline (B*):** " + ", ".join(f"`{k}={v}`" for k, v in sorted(bs.items())))

    lines += ["", "## Confirmed Mechanisms"]
    rows = _mechanism_rows(res, dates=dates, trade=trade)
    if rows:
        lines += [
            "| Family | Pattern | Search Gain (bits) | Unseen Gain (bits) | Null p | Break Date | Tradeable |",
            "|---|---|---:|---:|---|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['family']} | {r['pattern']} | {r['search_bits']} | {r['unseen_bits']} | "
                f"{r['p_null']} | {r['break_date']} | {r['tradeable']} |"
            )
    else:
        lines.append(
            "No pattern in the engine's vocabulary passed both the scrambled-copy null and the "
            "unseen-part confirmation check. This is not proof that no pattern exists."
        )

    lbits = res.get("ladder_bits") or {}
    if any(isinstance(v, dict) and v for v in lbits.values()):
        lines += ["", "## Baseline MDL Ladder (Lower Bits = Better)", "| Factor | Member | Code Length (bits) |", "|---|---|---:|"]
        for fac in sorted(lbits):
            d = lbits[fac]
            if not isinstance(d, dict):
                continue
            for mem, val in sorted(d.items(), key=lambda kv: kv[1]):
                lines.append(f"| {fac} | `{mem}` | {_fmt(val, 1)} |")

    if fc is not None and len(fc):
        fin = fc[np.isfinite(fc["sigma_bp"])]
        if len(fin):
            lines += [
                "",
                "## Prequential Density Forecast Summary",
                f"- **Scored Bars:** {len(fin):,}",
                f"- **Mean Scale (sigma):** {_fmt(float(fin['sigma_bp'].mean()), 2)} bp",
                f"- **Median Tail dof:** {_fmt(float(fin['dof'].median()), 2)}",
            ]

    if panel is not None and isinstance(panel, dict):
        best = panel.get("best") or {}
        lines += [
            "",
            "## Panel Forced-Unwind Check",
            f"- **Detected:** {panel.get('detected')}",
            f"- **Best Window:** days={best.get('n_days', '-')}, start={best.get('start_day', '-')}, "
            f"unwind={_fmt(best.get('unwind_bits'))} bits, shock={_fmt(best.get('shock_bits'))} bits, "
            f"diff={_fmt(best.get('unwind_minus_shock'))} bits",
        ]

    lines += [
        "",
        "## Method Notes & Limits",
        "- Strictly causal return forecasting: contemporaneous order flow is never used to predict same-bar returns.",
        "- A pass means unlikely to be chance in this window and held on the unseen last third; it is not proof the pattern will continue.",
        "- Tradeable labels depend on the stated round-trip cost assumption (spread + fees + slippage) and require a fresh holdout after the scan window.",
        "- Research software, not investment advice.",
    ]
    return "\n".join(lines) + "\n"


def render_html(
    name: str,
    res: dict,
    fc=None,
    dates: list | None = None,
    trade: list | None = None,
    panel: dict | None = None,
    holdout: dict | None = None,
) -> str:
    """Render a standalone offline HTML audit report (zero external CDN assets)."""
    esc = html.escape
    meta = res.get("world_meta") or {}
    ver = str(res.get("engine_version", "1.3.0"))
    acc = res.get("accepted") or []
    badge_cls = "pass" if acc else "none"
    badge_txt = f"PASSED ({len(acc)})" if acc else "NOT SHOWN"
    rows = _mechanism_rows(res, dates=dates, trade=trade)

    mech_html = (
        "<p class='muted'>No pattern in the engine's vocabulary passed both the scrambled-copy null and the "
        "unseen-part confirmation check. Not proof that no pattern exists.</p>"
    )
    if rows:
        trs = []
        for r in rows:
            trs.append(
                "<tr>"
                f"<td><code>{esc(r['family'])}</code></td>"
                f"<td>{esc(r['pattern'])}</td>"
                f"<td class='num'>{esc(r['search_bits'])}</td>"
                f"<td class='num'>{esc(r['unseen_bits'])}</td>"
                f"<td>{esc(r['p_null'])}</td>"
                f"<td>{esc(r['break_date'])}</td>"
                f"<td>{esc(r['tradeable'])}</td>"
                "</tr>"
            )
        mech_html = (
            "<table><thead><tr>"
            "<th>Family</th><th>Pattern</th><th class='num'>Search (bits)</th>"
            "<th class='num'>Unseen (bits)</th><th>Null p</th><th>Break Date</th><th>Tradeable</th>"
            "</tr></thead><tbody>" + "".join(trs) + "</tbody></table>"
        )

    ladder_html = ""
    lbits = res.get("ladder_bits") or {}
    if any(isinstance(v, dict) and v for v in lbits.values()):
        ltrs = []
        for fac in sorted(lbits):
            d = lbits[fac]
            if not isinstance(d, dict):
                continue
            for mem, val in sorted(d.items(), key=lambda kv: kv[1]):
                ltrs.append(f"<tr><td>{esc(fac)}</td><td><code>{esc(mem)}</code></td><td class='num'>{esc(_fmt(val, 1))}</td></tr>")
        ladder_html = (
            "<section><h2>Baseline MDL Ladder</h2>"
            "<p class='muted'>Lower prequential code length (bits) is better.</p>"
            "<table><thead><tr><th>Factor</th><th>Member</th><th class='num'>Bits</th></tr></thead>"
            "<tbody>" + "".join(ltrs) + "</tbody></table></section>"
        )

    fc_html = ""
    if fc is not None and len(fc):
        fin = fc[np.isfinite(fc["sigma_bp"])]
        if len(fin):
            fc_html = (
                "<section><h2>Prequential Density Forecast</h2>"
                "<div class='grid'>"
                f"<div class='card'><span class='lbl'>Scored Bars</span><strong>{len(fin):,}</strong></div>"
                f"<div class='card'><span class='lbl'>Mean Scale</span><strong>{esc(_fmt(float(fin['sigma_bp'].mean()), 2))} bp</strong></div>"
                f"<div class='card'><span class='lbl'>Median dof</span><strong>{esc(_fmt(float(fin['dof'].median()), 2))}</strong></div>"
                "</div></section>"
            )

    panel_html = ""
    if panel is not None and isinstance(panel, dict):
        best = panel.get("best") or {}
        panel_html = (
            "<section><h2>Panel Forced-Unwind Check</h2>"
            f"<p>Detected: <strong>{esc(str(panel.get('detected')))}</strong> | "
            f"Best window: n_days={esc(str(best.get('n_days', '-')))} | "
            f"unwind={esc(_fmt(best.get('unwind_bits')))} bits | "
            f"shock={esc(_fmt(best.get('shock_bits')))} bits | "
            f"diff={esc(_fmt(best.get('unwind_minus_shock')))} bits</p></section>"
        )

    holdout_li = ""
    if holdout:
        holdout_li = (
            f"<div><span class='lbl'>Fresh Holdout</span>"
            f"<strong>{esc(str(holdout.get('days')))} days ({esc(str(holdout.get('from', ''))[:10])} .. "
            f"{esc(str(holdout.get('to', ''))[:10])})</strong></div>"
        )
    bs_str = ", ".join(f"{k}={v}" for k, v in sorted((res.get("B_star") or {}).items())) or "-"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MTE {esc(ver)} - {esc(name)}</title>
<style>
  :root {{ --bg:#070c14; --panel:#0f1724; --line:#1f2f44; --ink:#eef4fa; --muted:#93a6bb; --teal:#2dd4bf; --steel:#9fb0c2; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:28px; background:var(--bg); color:var(--ink); font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--line); padding-bottom:16px; margin-bottom:20px; gap:16px; flex-wrap:wrap; }}
  h1 {{ margin:0; font-size:24px; letter-spacing:-0.01em; }}
  h2 {{ margin:0 0 10px; font-size:15px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }}
  section {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:18px; margin-bottom:16px; }}
  .badge {{ font-weight:700; padding:6px 12px; border-radius:999px; font-size:13px; letter-spacing:0.04em; }}
  .badge.pass {{ background:rgba(45,212,191,0.16); color:var(--teal); border:1px solid var(--teal); }}
  .badge.none {{ background:rgba(159,176,194,0.14); color:var(--steel); border:1px solid var(--steel); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; }}
  .card {{ background:rgba(255,255,255,0.02); border:1px solid var(--line); border-radius:8px; padding:12px; }}
  .lbl {{ display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin-bottom:4px; }}
  .muted {{ color:var(--muted); margin:0 0 8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); vertical-align:top; }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; }}
  footer {{ color:var(--muted); font-size:12px; margin-top:16px; line-height:1.6; }}
</style>
</head>
<body>
<main>
  <header>
    <div>
      <div class="lbl">Market Theory Engine {esc(ver)} · Audit Report</div>
      <h1>{esc(name)}</h1>
    </div>
    <span class="badge {badge_cls}">{esc(badge_txt)}</span>
  </header>
  <section>
    <h2>Window &amp; Baseline</h2>
    <div class="grid">
      <div><span class="lbl">Range</span><strong>{esc(str(meta.get('start', '?'))[:19])} .. {esc(str(meta.get('end', '?'))[:19])}</strong></div>
      <div><span class="lbl">Span</span><strong>{esc(str(meta.get('days', '?')))} days · {meta.get('n_bars', 0):,} bars</strong></div>
      <div><span class="lbl">Confirm Split</span><strong>from {esc(str(res.get('search_end', '?'))[:19])}</strong></div>
      <div><span class="lbl">Baseline B*</span><strong><code>{esc(bs_str)}</code></strong></div>
      {holdout_li}
    </div>
  </section>
  <section>
    <h2>Confirmed Mechanisms</h2>
    {mech_html}
  </section>
  {ladder_html}
  {fc_html}
  {panel_html}
  <footer>
    Strictly causal return forecasting (contemporaneous flow never predicts same-bar returns).
    A pass means unlikely to be chance in this window and held on the unseen last third; it is not proof the pattern will continue.
    Tradeable verdicts depend on the stated round-trip cost assumption and require a fresh holdout after the scan window.
    Research software, not investment advice.
  </footer>
</main>
</body>
</html>
"""


def write_reports(
    name: str,
    out_dir: str | pathlib.Path,
    res: dict,
    fc=None,
    dates: list | None = None,
    trade: list | None = None,
    panel: dict | None = None,
    holdout: dict | None = None,
) -> dict[str, pathlib.Path]:
    outd = pathlib.Path(out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    md_path = outd / f"{name}_report.md"
    html_path = outd / f"{name}_report.html"
    md_path.write_text(render_markdown(name, res, fc=fc, dates=dates, trade=trade, panel=panel, holdout=holdout), encoding="utf-8")
    html_path.write_text(render_html(name, res, fc=fc, dates=dates, trade=trade, panel=panel, holdout=holdout), encoding="utf-8")
    return {"report_md": md_path, "report_html": html_path}

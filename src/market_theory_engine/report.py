"""Self-contained Markdown and HTML audit reports for one ``mte check``.

Zero external CDN dependencies (renders cleanly offline). Reports every number honestly alongside
null p-values, unseen-part gains, break-date 90% CIs, fresh-holdout tradeable CIs, and caveats.
"""
from __future__ import annotations

import html
import pathlib

import numpy as np

from . import __version__
from .check import _utc, verdicts
from .view import bar_name, coverage, date_text, distinct, echoes, holds, how_many, leaks, limits, set_aside, small, trade_text, when


def _fmt(v, digits: int = 2, fallback: str = "-") -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return fallback


def _mechanism_rows(res: dict, dates: list | None = None, trade: list | None = None) -> list[dict]:

    rows = []
    every = verdicts(res)
    for i, v, n in distinct(every):
        d = dates[i] if (dates and i < len(dates) and isinstance(dates[i], dict)) else None
        t = trade[i] if (trade and i < len(trade) and isinstance(trade[i], dict)) else None
        rows.append({
            "pattern": v["pattern"] + (f" ({n} variants)" if n > 1 else "")
                       + ("" if holds(v) else f" (NOT confirmed: search number {v['counted']['tries']} with other own columns on these prices)") + (f" [the same edge also shows as: {'; '.join(echoes(every, i))}]" if echoes(every, i) else ""),
            "search_bits": _fmt(v["gain_bits_search"]),
            "unseen_bits": _fmt(v["gain_bits_unseen"]),
            "bp": _fmt(v["bp_unseen"], 1),
            "any_time": _fmt(v["bp_any_time"], 1),
            "trades": (f"{v['trades_unseen']:,}" if v["trades_unseen"] is not None else "-")
                      + (f" (WARNING: {v['big_move_trades']:,} {'holds' if v['big_move_trades'] == 1 else 'hold'} a move above 50% in one bar, check the prices)" if v.get("big_move_trades") else ""),
            "p_null": small(v["p_null"]) if v["p_null"] is not None else (v["p_null_text"] or "-"),
            "break_date": date_text(d) if d else "-",
            "tradeable": (trade_text(t, None) or "not tested, no holdout") if t else "-",
        })
    return rows


def _span(meta: dict) -> str:
    try:
        n = (_utc(meta["end"]).normalize() - _utc(meta["start"]).normalize()).days + 1
    except (KeyError, TypeError, ValueError):
        n = meta.get("days", "?")
    return f"{n} days, {meta.get('n_bars', 0):,} {bar_name(meta.get('bar_minutes'))} bars".replace("  ", " ")


def _sd(fin) -> str:
    return _fmt(float(np.sqrt(fin["var_bp2"]).mean() if "var_bp2" in fin else fin["sigma_bp"].mean()), 1)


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
    ver = res.get("engine_version", __version__)
    status = how_many(verdicts(res))
    lines = [
        f"# Market Theory Engine {ver} | {name}",
        "",
        f"**Patterns:** {status}",
        "",
        "## Data",
        f"- **Range:** {when(meta.get('start', '?'))} .. {when(meta.get('end', '?'))}",
        f"- **Size:** {_span(meta)}",
        *([f"- **Coverage:** {coverage(meta['coverage'])}"] if meta.get("coverage") else []),
        f"- **Test:** search to {when(res.get('search_end', '?'))}, confirm on the unseen rest",
    ]
    if holdout:
        lines.append(
            f"- **Holdout for costs:** {holdout.get('days')} days "
            f"({str(holdout.get('from', ''))[:10]} .. {str(holdout.get('to', ''))[:10]}, "
            f"{holdout.get('bars', 0):,} bars, not used by the search)"
        )
    bs = res.get("B_star") or {}
    if bs:
        lines.append("- **Comparison model:** " + ", ".join(f"`{k}={v}`" for k, v in sorted(bs.items())))

    lines += ["", "## Patterns"]
    rows = _mechanism_rows(res, dates=dates, trade=trade)
    if rows:
        lines += [
            "| Pattern | p | Unseen, bp per trade before costs | Same trade at any time, bp | Trades | Unseen, bits | Search, bits | Start or stop | After costs |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in rows:
            lines.append(
                f"| {r['pattern']} | {r['p_null']} | {r['bp']} | {r['any_time']} | {r['trades']} | {r['unseen_bits']} | {r['search_bits']} | "
                f"{r['break_date']} | {r['tradeable']} |"
            )
    else:
        lines.append(
            "None confirmed. Smaller patterns can still exist."
        )
    lines += ([""] if set_aside(verdicts(res)) else []) + [f"- **Set aside, true only against the forecast and not in the price itself:** {x}" for x in set_aside(verdicts(res))]
    lines += ([""] if leaks(res) else []) + [f"- **WARNING:** {x}" for x in leaks(res)]
    lines += ([""] if limits(res) else []) + [f"- **Limit of this file:** {x}" for x in limits(res)]

    lbits = res.get("ladder_bits") or {}
    if any(isinstance(v, dict) and v for v in lbits.values()):
        lines += ["", "## Comparison models (fewer bits = better; r = price, f = order flow)", "| Series | Model | Bits |", "|---|---|---:|"]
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
                "## Risk forecast",
                f"- **Bars forecast from the past only:** {len(fin):,}",
                f"- **Average sd:** {_sd(fin)} bp",
                f"- **Tail dof (median):** {_fmt(float(fin['dof'].median()), 1)}",
            ]

    if panel is not None and isinstance(panel, dict):
        best = panel.get("best") or {}
        lines += [
            "",
            "## Forced seller",
            f"- **Detected:** {panel.get('detected')}",
            f"- **Best Window:** days={best.get('n_days', '-')}, start={best.get('d0', best.get('start_day', '-'))}, "
            f"unwind={_fmt(best.get('unwind_bits'))} bits, shock={_fmt(best.get('shock_bits'))} bits, "
            f"diff={_fmt(best.get('unwind_minus_shock'))} bits",
        ]

    lines += [
        "",
        "## Notes",
        "- Confirmed = unlikely to be chance, and it held on the unseen part. It can stop at any time.",
        "- Forecasts use past bars only.",
        "- The cost is one flat number for spread, fees and slippage.",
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
    ver = str(res.get("engine_version", __version__))
    badge_cls = "pass" if any(holds(x) for _, x, _ in distinct(verdicts(res))) else "none"
    badge_txt = how_many(verdicts(res))
    rows = _mechanism_rows(res, dates=dates, trade=trade)

    mech_html = (
        "<p class='muted'>None confirmed. Smaller patterns can still exist.</p>"
    )
    if rows:
        trs = []
        for r in rows:
            trs.append(
                "<tr>"
                f"<td>{esc(r['pattern'])}</td>"
                + "".join(f"<td class='num'>{esc(r[k])}</td>" for k in ("p_null", "bp", "any_time", "trades", "unseen_bits", "search_bits")) +
                f"<td>{esc(r['break_date'])}</td>"
                f"<td>{esc(r['tradeable'])}</td>"
                "</tr>"
            )
        mech_html = (
            "<table><thead><tr>"
            "<th>Pattern</th><th class='num'>p</th><th class='num'>Unseen, bp per trade before costs</th>"
            "<th class='num'>Same trade at any time, bp</th><th class='num'>Trades</th>"
            "<th class='num'>Unseen, bits</th><th class='num'>Search, bits</th><th>Start or stop</th><th>After costs</th>"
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
            "<section><h2>Comparison models</h2>"
            "<p class='muted'>Fewer bits = better; r = price, f = order flow.</p>"
            "<table><thead><tr><th>Series</th><th>Model</th><th class='num'>Bits</th></tr></thead>"
            "<tbody>" + "".join(ltrs) + "</tbody></table></section>"
        )

    fc_html = ""
    if fc is not None and len(fc):
        fin = fc[np.isfinite(fc["sigma_bp"])]
        if len(fin):
            fc_html = (
                "<section><h2>Risk forecast</h2>"
                "<div class='grid'>"
                f"<div class='card'><span class='lbl'>Bars forecast from the past only</span><strong>{len(fin):,}</strong></div>"
                f"<div class='card'><span class='lbl'>Average sd</span><strong>{_sd(fin)} bp</strong></div>"
                f"<div class='card'><span class='lbl'>Tail dof (median)</span><strong>{esc(_fmt(float(fin['dof'].median()), 1))}</strong></div>"
                "</div></section>"
            )


    panel_html = ""
    if panel is not None and isinstance(panel, dict):
        best = panel.get("best") or {}
        panel_html = (
            "<section><h2>Forced seller</h2>"
            f"<p>Detected: <strong>{esc(str(panel.get('detected')))}</strong> | "
            f"Best window: n_days={esc(str(best.get('n_days', '-')))} | "
            f"unwind={esc(_fmt(best.get('unwind_bits')))} bits | "
            f"shock={esc(_fmt(best.get('shock_bits')))} bits | "
            f"diff={esc(_fmt(best.get('unwind_minus_shock')))} bits</p></section>"
        )

    holdout_li = ""
    if holdout:
        holdout_li = (
            f"<div><span class='lbl'>Holdout for costs</span>"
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
      <div class="lbl">Market Theory Engine {esc(ver)}</div>
      <h1>{esc(name)}</h1>
    </div>
    <span class="badge {badge_cls}">{esc(badge_txt)}</span>
  </header>
  <section>
    <h2>Data</h2>
    <div class="grid">
      <div><span class="lbl">Range</span><strong>{esc(when(meta.get('start', '?')))} .. {esc(when(meta.get('end', '?')))}</strong></div>
      <div><span class="lbl">Size</span><strong>{esc(_span(meta))}</strong></div>
      {f'<div><span class="lbl">Coverage</span><strong>{esc(coverage(meta["coverage"]))}</strong></div>' if meta.get("coverage") else ""}
      <div><span class="lbl">Unseen part</span><strong>from {esc(when(res.get('search_end', '?')))}</strong></div>
      <div><span class="lbl">Comparison model</span><strong><code>{esc(bs_str)}</code></strong></div>
      {holdout_li}
    </div>
  </section>
  <section>
    <h2>Patterns</h2>
    {mech_html}
    {"".join(f"<p class='muted'>Set aside, true only against the forecast and not in the price itself: {esc(x)}</p>" for x in set_aside(verdicts(res)))}
    {"".join(f"<p><b>WARNING:</b> {esc(x)}</p>" for x in leaks(res))}
    {"".join(f"<p class='muted'>Limit of this file: {esc(x)}</p>" for x in limits(res))}
  </section>
  {fc_html}
  {ladder_html}
  {panel_html}
  <footer>
    Confirmed = unlikely to be chance, and it held on the unseen part. It can stop at any time. Forecasts use past bars only.
    The cost is one flat number for spread, fees and slippage.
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

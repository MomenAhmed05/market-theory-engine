"""Verdict card for ``mte check``: a 1600 x 900 PNG to share.

Matches the dark near-black / teal / steel palette of v1.2.3 and adds optional vertical
break-day markers when ``dates`` is supplied (default output is unchanged when ``dates=None``).
"""
from __future__ import annotations

import pathlib
import textwrap

import pandas as pd

BLACK, HAIR = "#05080f", "#1d2a38"
INK, SOFT, DIM = "#f1f6fa", "#cfdbe4", "#8fa1b2"
TEAL, STEEL, AMBER = "#2dd4bf", "#9fb0c2", "#f59e0b"


def _font(names: list[str]) -> str:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), "DejaVu Sans")


def _trade_card_line(trade, cost_bp, holdout=None) -> str:
    c = f"{float(cost_bp):g}" if cost_bp is not None else "?"
    parts = []
    for t in (trade or [])[:3]:
        if not t.get("computable"):
            parts.append("not computable")
        elif t.get("verdict") == "NOT ASSESSED":
            parts.append("NOT ASSESSED (no fresh holdout)")
        elif not t.get("n_firings"):
            parts.append(f"{t.get('verdict')} (no holdout firings)")
        else:
            parts.append(f"{t.get('verdict')} (net {t['net_bp']:.1f} bp, n {t['n_firings']})")
    body = " | ".join(parts) if parts else "no passed pattern to score"
    where = f" on the last {holdout['days']}-day holdout" if holdout else ""
    line = (
        f"tradeable at {c} bp round trip{where} (flat cost; spread + fees + slippage are the user's to set): "
        f"{body}"
    )
    return line[:190]


def verdict_card(name, frame, res, path, trade=None, cost_bp=None, holdout=None, dates=None):
    """Draw the verdict card PNG for one scan result. Returns the written path."""
    import sys

    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .check import verdicts

    sans = _font(["Inter", "Segoe UI", "Helvetica Neue", "Arial"])
    mono = _font(["Space Mono", "Cascadia Mono", "Consolas", "DejaVu Sans Mono"])
    v = verdicts(res)
    meta = res.get("world_meta", {})
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BLACK)
    fig.text(0.04, 0.93, "MARKET THEORY ENGINE  /  VERDICT", color=SOFT, fontsize=13, fontfamily=mono)
    win = f"{str(meta.get('start', ''))[:10]}  ->  {str(meta.get('end', ''))[:10]}"
    fig.text(
        0.96, 0.93, f"{name.split('_')[0]}  ·  5-MIN BARS  ·  {win}",
        color=SOFT, fontsize=13, fontfamily=mono, ha="right",
    )
    y = 0.68
    if v:
        fig.text(0.04, 0.80, "PASSED", color=TEAL, fontsize=54, fontweight="bold", fontfamily=sans)
        fig.text(
            0.04, 0.745,
            f"{len(v)} pattern{'s' if len(v) > 1 else ''} beat scrambled copies of the same data "
            "and held on the unseen part",
            color=SOFT, fontsize=16, fontfamily=sans,
        )
        for x in v[:3]:
            lines = textwrap.wrap(x["pattern"], 100)[:3]
            fig.text(0.04, y, "\n".join(lines), color=INK, fontsize=16, fontfamily=mono, va="top", linespacing=1.3)
            y -= 0.036 * len(lines)
            bits = []
            if x.get("p_null_text") is not None:
                bits.append(f"scrambled-copy p {x['p_null_text']}")
            if x["gain_bits_unseen"] is not None:
                bits.append(f"gain on unseen part {x['gain_bits_unseen']:.1f} bits")
            fig.text(0.04, y - 0.004, "   ".join(bits), color=DIM, fontsize=13, fontfamily=sans, va="top")
            y -= 0.06
    else:
        fig.text(0.04, 0.80, "NOT SHOWN", color=STEEL, fontsize=54, fontweight="bold", fontfamily=sans)
        fig.text(
            0.04, 0.745,
            "No pattern in the engine's vocabulary passed in this window. Not proof that none exists.",
            color=SOFT, fontsize=16, fontfamily=sans,
        )
    top = min(0.55, y - 0.07) if v else 0.64
    ax = fig.add_axes([0.04, 0.12, 0.92, top - 0.12], facecolor=BLACK)
    ts = pd.to_datetime(frame["ts"], utc=True)
    ax.plot(ts, frame["close"].to_numpy(float), color=SOFT, lw=1.0)
    se = res.get("search_end")
    if se not in (None, "None"):
        se_ts = pd.Timestamp(se)
        se_ts = se_ts.tz_localize("UTC") if se_ts.tzinfo is None else se_ts.tz_convert("UTC")
        ax.axvspan(se_ts, ts.max(), color=TEAL, alpha=0.10, lw=0)
        ax.text(se_ts, 1.02, "  unseen part: the check", transform=ax.get_xaxis_transform(), color=TEAL, fontsize=12, fontfamily=mono)
        ax.text(ts.min(), 1.02, "search part", transform=ax.get_xaxis_transform(), color=DIM, fontsize=12, fontfamily=mono)
    if dates:
        seen_d: set[str] = set()
        for d in dates:
            if isinstance(d, dict) and d.get("declared") and d.get("date") and str(d["date"]) not in seen_d:
                dt_str = str(d["date"])
                seen_d.add(dt_str)
                dt_ts = pd.Timestamp(dt_str, tz="UTC")
                ax.axvline(dt_ts, color=AMBER, ls="--", lw=1.2, alpha=0.85)
                ax.text(
                    dt_ts, 0.96, f" {d.get('direction', 'break')} {dt_str}",
                    transform=ax.get_xaxis_transform(), color=AMBER, fontsize=10,
                    fontfamily=mono, va="top",
                )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(HAIR)
    ax.tick_params(colors=DIM, labelsize=11)
    ax.grid(color=HAIR, lw=0.6)
    if trade is not None:
        fig.text(0.04, 0.085, _trade_card_line(trade, cost_bp, holdout), color=DIM, fontsize=11, fontfamily=sans)
    fig.text(
        0.04, 0.035,
        "github.com/MomenAhmed05/market-theory-engine   ·   pip install market-theory-engine",
        color=DIM, fontsize=12, fontfamily=mono,
    )
    fig.text(
        0.96, 0.035,
        "A pass is not a forecast that the pattern continues. Not investment advice.",
        color=DIM, fontsize=12, fontfamily=sans, ha="right",
    )
    out_p = pathlib.Path(path)
    fig.savefig(out_p, facecolor=BLACK)
    plt.close(fig)
    return out_p

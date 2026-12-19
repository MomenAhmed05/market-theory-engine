"""Verdict card for ``mte check``: a 1600 x 900 PNG to share (the benchmark-card palette: near-black, teal = passed,
steel = not shown). It shows the market and window, PASSED / NOT SHOWN, each passed pattern in one sentence with its
scrambled-copy p-value and its gain on the unseen part, and the price over the window with the unseen part shaded.
Everything comes from the scan result; nothing is recomputed."""
from __future__ import annotations

import pathlib
import textwrap

import pandas as pd

BLACK, HAIR = "#05080f", "#1d2a38"
INK, SOFT, DIM = "#f1f6fa", "#cfdbe4", "#8fa1b2"
TEAL, STEEL = "#2dd4bf", "#9fb0c2"


def _font(names):
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), "DejaVu Sans")


def verdict_card(name, frame, res, path):
    """Draw the card for one scan result. frame: the prepared bars (ts, close); returns the PNG path."""
    import sys

    import matplotlib
    if "matplotlib.pyplot" not in sys.modules:                    # no screen needed; keep a caller's backend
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
    fig.text(0.96, 0.93, f"{name.split('_')[0]}  ·  5-MIN BARS  ·  {win}", color=SOFT, fontsize=13,
             fontfamily=mono, ha="right")
    y = 0.68
    if v:
        fig.text(0.04, 0.80, "PASSED", color=TEAL, fontsize=54, fontweight="bold", fontfamily=sans)
        fig.text(0.04, 0.745, f"{len(v)} pattern{'s' if len(v) > 1 else ''} beat scrambled copies of the same data "
                              "and held on the unseen part", color=SOFT, fontsize=16, fontfamily=sans)
        for x in v[:3]:
            lines = textwrap.wrap(x["pattern"], 100)[:3]           # long sentences wrap; never run off the card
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
        fig.text(0.04, 0.745, "No pattern in the engine's vocabulary passed in this window. Not proof that none exists.",
                 color=SOFT, fontsize=16, fontfamily=sans)
    top = min(0.55, y - 0.07) if v else 0.64                      # the chart takes the space the sentences leave
    ax = fig.add_axes([0.04, 0.12, 0.92, top - 0.12], facecolor=BLACK)
    ts = pd.to_datetime(frame["ts"], utc=True)
    ax.plot(ts, frame["close"].to_numpy(float), color=SOFT, lw=1.0)
    se = res.get("search_end")
    if se not in (None, "None"):
        se = pd.Timestamp(se)
        se = se.tz_localize("UTC") if se.tzinfo is None else se
        ax.axvspan(se, ts.max(), color=TEAL, alpha=0.10, lw=0)
        ax.text(se, 1.02, "  unseen part: the check", transform=ax.get_xaxis_transform(), color=TEAL,
                fontsize=12, fontfamily=mono)
        ax.text(ts.min(), 1.02, "search part", transform=ax.get_xaxis_transform(), color=DIM, fontsize=12,
                fontfamily=mono)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(HAIR)
    ax.tick_params(colors=DIM, labelsize=11)
    ax.grid(color=HAIR, lw=0.6)
    fig.text(0.04, 0.035, "github.com/MomenAhmed05/market-theory-engine   ·   pip install market-theory-engine",
             color=DIM, fontsize=12, fontfamily=mono)
    fig.text(0.96, 0.035, "A pass is not a forecast that the pattern continues. Not investment advice.",
             color=DIM, fontsize=12, fontfamily=sans, ha="right")
    path = pathlib.Path(path)
    fig.savefig(path, facecolor=BLACK)
    plt.close(fig)
    return path

"""Verdict card for ``mte check``: a portrait PNG to share (1080 x 1350 layout, saved at double size).

Same look as the project figures: dark teal grain light, thin panels, serif numbers. It needs only matplotlib; the
fonts are in the package. Every text is measured before it is drawn, so nothing is cut or overlaps.
"""
from __future__ import annotations

import functools
import pathlib
import re

import numpy as np
import pandas as pd

W, H = 1080, 1350
X0, X1 = 72, 1008
BLACK, HAIR, PANEL = "#05080f", "#1b2b36", "#05080f"
INK, SOFT, DIM = "#f1f6fa", "#cfdbe4", "#8fa1b2"
TEAL, STEEL, STEEL2, CORAL, AMBER = "#2dd4bf", "#9fb0c2", "#5d6d7e", "#fb7185", "#f2c46b"
FONTS = pathlib.Path(__file__).resolve().parent / "data" / "fonts"
ROWS = 4


@functools.lru_cache(maxsize=None)
def _fp(kind: str):
    from matplotlib.font_manager import FontProperties

    return FontProperties(fname=str(FONTS / f"{kind}.ttf"))


@functools.lru_cache(maxsize=4096)
def _width(text: str, kind: str, px: float) -> float:
    from matplotlib.textpath import TextPath

    if not text.strip():
        return 0.3 * px * len(text)
    return float(TextPath((0, 0), text + ".", size=px, prop=_fp(kind)).get_extents().x1)


def _wrap(text: str, kind: str, px: float, width: float, most: int = 9) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if cur and _width(t, kind, px) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    if len(lines) > most:
        lines = lines[:most]
        while _width(lines[-1] + " ...", kind, px) > width and " " in lines[-1]:
            lines[-1] = lines[-1].rsplit(" ", 1)[0]
        lines[-1] += " ..."
    return lines


def _background(seed: int = 11) -> np.ndarray:
    """Soft teal light bands with film grain; the lower half stays dark so that text is easy to read."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x, y = x / W, y / H
    bend = 0.16 * np.sin(5.2 * y + 0.6) + 0.07 * np.sin(11 * y + 2.0)
    a = np.exp(-(((x - 0.70 - bend + 0.55 * (y - 0.25)) / 0.17) ** 2)) * np.exp(-((y / 0.46) ** 2))
    b = np.exp(-(((x + 0.05) / 0.42) ** 2 + ((y - 0.02) / 0.24) ** 2))
    c = np.exp(-(((x - 1.05) / 0.5) ** 2 + ((y - 0.45) / 0.35) ** 2))
    v = 0.72 * a + 0.62 * b + 0.20 * c
    v = np.clip(v * (1.0 + 0.30 * rng.standard_normal((H, W), dtype=np.float32)) + 0.012 * rng.standard_normal((H, W), dtype=np.float32), 0, 1)
    stops = np.array([[4, 7, 12], [11, 38, 54], [20, 87, 99], [79, 179, 166]], dtype=np.float32) / 255
    k = np.array([0.0, 0.30, 0.68, 1.25])
    return np.stack([np.interp(v, k, stops[:, j]) for j in range(3)], -1)


class _Page:
    """Pixel canvas: x to the right, y down, text placed by its baseline."""

    def __init__(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BLACK)
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.imshow(_background(), extent=(0, W, H, 0), aspect="auto", interpolation="bilinear", zorder=0)
        self.ax.set(xlim=(0, W), ylim=(H, 0))
        self.ax.axis("off")

    def text(self, x, y, s, kind="sans", px=18.0, color=SOFT, ha="left"):
        self.ax.text(x, y, s, fontproperties=_fp(kind), fontsize=px * 0.72, color=color, ha=ha, va="baseline", zorder=5,
                     parse_math=False)

    def spaced(self, x, y, s, px=15.0, color=SOFT, gap=0.2, ha="left"):
        """Mono capitals with letter spacing."""
        step = px * (0.612 + gap)
        x = x - step * len(s) + px * gap if ha == "right" else x
        for j, ch in enumerate(s):
            if ch != " ":
                self.text(x + j * step, y, ch, "mono", px, color)
        return x + step * len(s)

    def box(self, x, y, w, h, face=PANEL, edge=HAIR, alpha=0.93):
        from matplotlib.patches import Rectangle

        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor="none", alpha=alpha, zorder=2))
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge, lw=0.8, zorder=3))

    def line(self, xs, ys, color=HAIR, lw=0.8, z=3, **kw):
        kw.setdefault("solid_capstyle", "butt")
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, **kw)

    def para(self, x, y, s, kind, px, color, width, lead, most=9) -> float:
        for ln in _wrap(s, kind, px, width, most):
            self.text(x, y, ln, kind, px, color)
            y += lead
        return y


def _short(pattern: str) -> tuple[str, str]:
    """(condition, effect) of one pattern sentence, in as few words as possible."""
    s = re.sub(r"the next \d+ five-minute bars? \(([^)]+)\)", r"the next \1", pattern)
    s = re.sub(r" of its recent past", "", s)
    s = re.sub(r"^When its ", "Its ", re.sub(r"^When the ", "The ", s))
    a, _, b = s.partition(": ")
    q = re.match(r"(?:When )?(?:Its |its |The |the )?(?:own )?(.+?) is among the (highest|lowest) (\S+%)(.*)$", a)
    if q:                                                       # the level first: it must never be cut off
        what = q.group(1).replace(" (in units of its normal size)", "").replace(" over the last ", ", last ")
        a = f"{q.group(2)} {q.group(3)}: {what}{q.group(4)}"
    return a[:1].upper() + a[1:], b[:1].upper() + b[1:]


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _headline(n: int, pays: int, scored: bool) -> str:
    if not n:
        return "No pattern passed the test in this window"
    head = f"{n} pattern{'s' if n != 1 else ''} hold{'s' if n == 1 else ''} on unseen days"
    if scored:
        return head + (f"; {pays} pay{'s' if pays == 1 else ''} the cost" if pays else "; none is proven to pay its cost")
    return head


def _series_panel(p: _Page, y: float, h: float, ts: np.ndarray, v: np.ndarray, title: str, right: str, color: str,
                  zero: bool, shade=None, marks=()) -> None:
    from matplotlib.ticker import MaxNLocator

    p.box(X0, y, X1 - X0, h)
    p.spaced(X0 + 26, y + 40, title.upper(), 14.5, INK, 0.16)
    p.spaced(X1 - 26, y + 40, right.upper(), 14.5, color, 0.16, "right")
    x0, x1, y0, y1 = X0 + 92, X1 - 30, y + 72, y + h - 46
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    ticks = MaxNLocator(4).tick_values(lo, hi)
    lo, hi = float(ticks[0]), float(ticks[-1])
    hi = hi if hi > lo else lo + 1.0
    sx = lambda t: x0 + (t - ts[0]) / max(ts[-1] - ts[0], 1) * (x1 - x0)
    sy = lambda q: y1 - (q - lo) / (hi - lo) * (y1 - y0)
    for t in ticks:
        base = zero and abs(t) < 1e-9
        p.line([x0, x1], [sy(t)] * 2, STEEL2 if base else HAIR, 1.0 if base else 0.7)
        p.text(x0 - 14, sy(t) + 5, f"{t:,.10g}".replace("-", "\u2212"), "mono", 14, DIM, "right")
    tag = (0.0, 0.0)
    if shade is not None and ts[0] < shade < ts[-1]:
        tag = (sx(shade), sx(shade) + _width("unseen days", "sans", 13.5) + 20)
        p.ax.fill_between([sx(shade), x1], y0, y1, color=TEAL, alpha=0.09, lw=0, zorder=3)
        p.box(sx(shade) + 1, y0 + 1, _width("unseen days", "sans", 13.5) + 18, 25, face="#061a1d", edge="none", alpha=1.0)
        p.text(sx(shade) + 9, y0 + 18, "unseen days", "sans", 13.5, TEAL)
    k = np.unique(np.linspace(0, len(ts) - 1, min(len(ts), 900)).astype(int))
    X, Y = sx(ts[k].astype(float)), sy(v[k])
    if zero:
        p.ax.fill_between(X, Y, sy(0.0), color=color, alpha=0.16, lw=0, zorder=3)
    p.line(X, Y, color, 1.6, 4, solid_joinstyle="round")
    p.ax.plot([X[-1]], [Y[-1]], "o", color=color, ms=5, zorder=5)
    for m in marks:
        if ts[0] < m < ts[-1]:
            p.line([sx(m)] * 2, [y0 + (28 if tag[0] <= sx(m) <= tag[1] else 0), y1], AMBER, 1.1, 2.5, ls=(0, (4, 3)))
    form = "%Y-%m" if (ts[-1] - ts[0]) / 86_400 > 200 else "%Y-%m-%d"
    for q in np.linspace(0, 1, 5):
        t = pd.Timestamp(int(ts[0] + q * (ts[-1] - ts[0])), unit="s")
        p.text(x0 + q * (x1 - x0), y1 + 27, t.strftime(form), "mono", 14, DIM, {0.0: "left", 1.0: "right"}.get(float(q), "center"))


def verdict_card(name, frame, res, path, trade=None, cost_bp=None, holdout=None, dates=None):
    """Draw the verdict card PNG for one scan result. Returns the written path."""
    from .check import needs_first_bar, verdicts
    from .view import distinct, holds

    v = sorted((x for _, x, _ in distinct(verdicts(res)) if holds(x)), key=lambda x: -(x.get("gain_bits_unseen") or 0.0))
    meta = res.get("world_meta") or {}
    own = [t for t, x in zip(trade or [], verdicts(res)) if x.get("echo_of") is None and not x.get("forecast_only")]          # an echo is not one more trade
    scored = [t for t in own if isinstance(t, dict) and t.get("computable") and t.get("verdict") not in (None, "NOT ASSESSED")]
    pays = sum(t["verdict"] == "TRADEABLE" for t in scored)
    cost = f"{float(cost_bp):g}" if cost_bp is not None else None
    p = _Page()

    # top line, headline, test line
    label = str(name).split("_")[0]
    p.spaced(44, 52, "MARKET THEORY ENGINE  /  VERDICT", 15, SOFT, 0.26)
    p.spaced(W - 44, 52, label.upper(), 15, SOFT, 0.26, "right")
    bar = int(meta.get("bar_minutes") or 5)
    bars = "DAILY BARS" if bar >= 1440 else (f"{bar // 60}-HOUR BARS" if bar >= 60 and bar % 60 == 0 else f"{bar}-MINUTE BARS")
    a, b = str(meta.get("start", ""))[:10], str(meta.get("end", ""))[:10]
    p.spaced(X0, 122, f"{bars} / {a} TO {b}", 15, SOFT, 0.26)
    y = p.para(X0, 178, _headline(len(v), pays, bool(scored)), "bold", 40, INK, X1 - X0, 49, 3)
    p.box(X0, y - 21, 66, 30, alpha=0.0, edge="#1c7f78")
    p.spaced(X0 + 11, y - 1, "TEST", 13, TEAL, 0.24)
    test = "The engine searches the first two thirds of the days and checks each pattern on the last third."
    if holdout:
        test += f" Costs are tested on {holdout['days']} later days that the search never saw."
    y = p.para(X0 + 86, y, test, "sans", 18, SOFT, X1 - X0 - 86, 28, 3)

    # up to three numbers
    cells = [("Patterns", str(len(v)), TEAL if v else STEEL, "passed on unseen days")]
    if scored:
        cells.append(("After costs", f"{pays}/{len(scored)}", TEAL if pays else CORAL, f"price patterns proven to pay a {cost} bp cost"))
    elif cost is not None and v:
        cells.append(("Cost", "?", STEEL, "not tested: no later days were kept"))
    if len(cells) < 3:
        nb = int(meta.get("n_bars") or 0)
        cells.append(("Data", f"{nb / 1e6:.1f}M" if nb >= 1e6 else f"{nb / 1e3:.0f}k", STEEL, "price bars used"))
    if len(cells) < 3 and a and b:
        cells.append(("Window", str((_utc(b) - _utc(a)).days + 1), STEEL, "days"))
    y0, h = y + 4, 184
    p.box(X0, y0, X1 - X0, h)
    cw = (X1 - X0) / len(cells)
    for j, (t, big, col, sub) in enumerate(cells):
        x = X0 + j * cw
        if j:
            p.line([x, x], [y0, y0 + h])
        p.spaced(x + 24, y0 + 38, t.upper(), 14.5, INK, 0.2)
        p.text(x + 23, y0 + 107, big, "serif", 62, col)
        p.para(x + 24, y0 + 140, sub, "sans", 15.5, DIM, cw - 44, 22, 2)
    y = y0 + h + 22

    # strongest patterns
    foot = 1290
    room = foot - 78 - 262 - 22 - y
    top = v[: min(ROWS, max(1, int((room - 58) // 72)))]
    if top:
        h = 58 + 72 * len(top)
        p.box(X0, y, X1 - X0, h)
        p.spaced(X0 + 26, y + 37, "STRONGEST PATTERNS" if len(v) > len(top) else "PATTERNS", 14.5, INK, 0.16)
        p.spaced(X1 - 26, y + 37, "UNSEEN EVIDENCE, BITS", 14.5, INK, 0.16, "right")
        most = max((x.get("gain_bits_unseen") or 0.0) for x in top) or 1.0
        bx, bw = 742, 164
        for j, x in enumerate(top):
            r = y + 58 + 72 * j
            p.line([X0, X1], [r, r])
            cond, eff = _short(x["pattern"])
            wd = bx - X0 - 50
            p.text(X0 + 26, r + 31, _wrap(cond, "sans", 17, wd, 1)[0], "sans", 17, INK)
            p.text(X0 + 26, r + 55, _wrap(eff, "sans", 14.5, wd, 1)[0], "sans", 14.5, DIM)
            g = float(x.get("gain_bits_unseen") or 0.0)
            p.line([bx, bx + bw], [r + 36] * 2, HAIR, 7)
            p.line([bx, bx + max(3.0, bw * max(g, 0.0) / most)], [r + 36] * 2, TEAL, 7, 4)
            p.text(X1 - 26, r + 46, f"{g:.0f}" if g >= 10 else f"{g:.1f}", "serif", 30, TEAL, "right")
        y += h + 22

    # chart: the price with the unseen part
    h = foot - 78 - 22 - y
    turns = sorted({str(d["date"]): d for d in (dates or []) if isinstance(d, dict) and d.get("declared") and d.get("date")}.items())
    ts = pd.DatetimeIndex(pd.to_datetime(frame["ts"], utc=True)).as_unit("s").asi8
    c = frame["close"].to_numpy(float)
    ok = np.isfinite(c)
    se = res.get("search_end")
    _series_panel(p, y, h, ts[ok], c[ok], "Price", "", SOFT, False,
                  shade=_utc(se).timestamp() if se not in (None, "None") else None, marks=[_utc(k).timestamp() for k, _ in turns])
    y += h + 32
    note = []
    n_first = needs_first_bar(v)
    if n_first:
        note.append(f"{n_first} of the {len(v)} patterns need{'s' if n_first == 1 else ''} the very first bar and cannot be traded.")
    if turns:
        k, d = turns[-1]
        note.append(f"Dashed lines: {len(turns)} pattern{'s' if len(turns) > 1 else ''} started or stopped, the last on {k}.")
    if not v:
        note.append("This is not proof that no pattern exists: the engine can miss small ones.")
    note.append("A pass is not a forecast that the pattern continues. Not investment advice.")
    p.para(X0, y, " ".join(note), "sans", 16, SOFT, X1 - X0, 25, 2)

    # footer
    p.box(-2, foot, W + 4, H - foot + 2, alpha=0.96)
    x = 44
    for t, s in (("CODE", "github.com/MomenAhmed05/market-theory-engine"), ("INSTALL", "pip install market-theory-engine")):
        p.ax.plot([x + 3], [foot + 32], "o", color=CORAL, ms=4.5, zorder=5)
        x = p.spaced(x + 16, foot + 37, t, 14.5, INK, 0.2) + 8
        p.text(x, foot + 37, s, "mono", 14.5, DIM)
        x += _width(s, "mono", 14.5) + 34
    out = pathlib.Path(path)
    p.fig.savefig(out, dpi=200, facecolor=BLACK)
    return out

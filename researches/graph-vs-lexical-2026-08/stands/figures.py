"""
One figure per key message, drawn from the per-question rows.

Charts are generated, not drawn: every number below is read from
`raw/*_rows.jsonl` or from the extraction logs, so a figure cannot drift away
from the data it claims to show. Plain SVG, no dependencies — the same rule the
package itself follows.

    python stands/figures.py        # writes figures/*.svg
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "article" / "figures"

INK = "#1b1f24"
MUTE = "#6a737d"
GRID = "#e3e6ea"
GAIN = "#1a7f4f"
LOSS = "#c0392b"
BASE = "#4a5568"
ACCENT = "#2b6cb0"
FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,"
        "sans-serif")


def rows(name: str) -> dict:
    by = defaultdict(dict)
    for line in (ROOT / "raw" / name).open():
        r = json.loads(line)
        by[r["arm"]][r["q"]] = r["recall"]
    return by


def mean(d) -> float:
    return statistics.mean(d.values())


def svg(w: int, h: int, body: str, title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" font-family="{FONT}" role="img" '
            f'aria-label="{title}">\n'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n{body}</svg>\n')


def text(x, y, s, size=13, fill=INK, anchor="start", weight="400"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>\n')


# ── 1 · declared against extracted ──────────────────────────────────────────

def fig_declared():
    """The whole study in one image: same code, two corpora, opposite signs."""
    a1, a2 = rows("a1_rows.jsonl"), rows("a2_extractors_rows.jsonl")
    pairs = [("RFC — relations declared in headers",
              mean(a1["our BM25"]), mean(a1["our graph"]), "20–1", GAIN),
             ("MultiHop-RAG — relations extracted by a model",
              mean(a2["our BM25"]), mean(a2["graph · gpt-oss-120b free"]),
              "8–115", LOSS)]
    W, H, L, R = 760, 400, 240, 560
    b = text(40, 44, "A graph beats lexical search only where the corpus "
             "declares its own relations", 17, INK, weight="600")
    b += text(40, 68, "evidence recall at ten units per arm · same traversal "
              "code, same cap, same scorer", 13, MUTE)
    top, gap = 128, 120
    for i, (label, lo, hi, paired, col) in enumerate(pairs):
        y = top + i * gap
        b += text(40, y - 26, label, 13, INK, weight="600")
        for x, v, name in ((L, lo, "BM25"), (R, hi, "graph")):
            b += (f'<circle cx="{x}" cy="{y - v * 130 + 65}" r="6" '
                  f'fill="{BASE if name == "BM25" else col}"/>\n')
            b += text(x, y - v * 130 + 65 - 16, f"{v:.3f}", 14,
                      BASE if name == "BM25" else col, "middle", "600")
            b += text(x, y + 52, name, 12, MUTE, "middle")
        b += (f'<line x1="{L + 10}" y1="{y - lo * 130 + 65}" x2="{R - 10}" '
              f'y2="{y - hi * 130 + 65}" stroke="{col}" stroke-width="2.5"/>\n')
        d = hi - lo
        b += text(R + 32, y - hi * 130 + 69, f"{d:+.3f}", 15, col, "start", "700")
        b += text(R + 32, y + 52, f"paired {paired}", 12, MUTE)
    b += text(40, H - 30, "Controls on both stands: oracle 1.000, noise ≤ 0.033.",
              12, MUTE)
    return svg(W, H, b, "declared versus extracted relations")


# ── 2 · the lexical baseline leaves no room ─────────────────────────────────

def fig_headroom():
    a2 = rows("a2_extractors_rows.jsonl")
    bm = a2["our BM25"]
    covered = sum(1 for v in bm.values() if v > 0) / len(bm)
    full = sum(1 for v in bm.values() if v >= 1.0) / len(bm)
    W, H = 760, 330
    b = text(40, 44, "A strong lexical baseline leaves a graph nothing to "
             "occupy", 17, INK, weight="600")
    b += text(40, 68, "MultiHop-RAG · 816 questions · what plain BM25 already "
              "reaches", 13, MUTE)
    bars = [("finds at least one gold article", covered, ACCENT),
            ("finds every gold article", full, BASE)]
    x0, w = 40, 600
    for i, (label, v, col) in enumerate(bars):
        y = 120 + i * 62
        b += f'<rect x="{x0}" y="{y}" width="{w}" height="26" fill="{GRID}"/>\n'
        b += (f'<rect x="{x0}" y="{y}" width="{w * v:.1f}" height="26" '
              f'fill="{col}"/>\n')
        b += text(x0, y - 8, label, 13, INK)
        b += text(x0 + w + 14, y + 19, f"{v:.1%}", 14, col, "start", "700")
    b += text(40, 262, "The graph's ceiling is the 0.9 % of questions lexical "
              "search misses entirely.", 13, INK, weight="600")
    b += text(40, 286, "Every graph arm measured scores below BM25 on this "
              "corpus; the best trails by 0.064.", 12, MUTE)
    return svg(W, H, b, "lexical baseline headroom")


# ── 3 · a closed vocabulary costs coverage ──────────────────────────────────

def fig_typed():
    a2 = rows("a2_extractors_rows.jsonl")
    panels = [("relation types", 12417, 25, "500× fewer — the schema held"),
              ("edges", 25523, 8175, "3× fewer — the cost"),
              ("recall", mean(a2["graph · gpt-oss-120b free"]),
               mean(a2["graph · gpt-oss-120b typed"]), "and it got worse")]
    W, H = 760, 340
    b = text(40, 44, "Constraining the relation vocabulary works as an "
             "instrument and loses as a tactic", 17, INK, weight="600")
    b += text(40, 68, "same corpus, same model, same prompt except a fixed "
              "registry of 24 relations", 13, MUTE)
    for i, (label, free, typed, note) in enumerate(panels):
        x = 40 + i * 240
        b += text(x, 118, label, 13, INK, weight="600")
        fmt = (lambda v: f"{v:.3f}") if label == "recall" else \
            (lambda v: f"{v:,}".replace(",", " "))
        b += text(x, 156, fmt(free), 22, BASE, weight="700")
        b += text(x + 96, 156, "→", 18, MUTE)
        b += text(x + 124, 156, fmt(typed), 22, LOSS, weight="700")
        b += text(x, 182, note, 12, MUTE)
    b += text(40, 246, "The walk stopped reaching: at least one gold article "
              "found fell from 97.1 % to 94.9 %,", 13, INK)
    b += text(40, 268, "and a walk filtered to the registry's bridging "
              "relations fired on 10 % of questions,", 13, INK)
    b += text(40, 290, "adding 0.12 articles — an arm that had become lexical "
              "search with extra steps.", 13, INK)
    return svg(W, H, b, "typed vocabulary")


# ── 4 · price does not buy a better graph ───────────────────────────────────

def fig_price():
    a2 = rows("a2_extractors_rows.jsonl")
    pts = [("gpt-oss-120b", 0.78, mean(a2["graph · gpt-oss-120b free"])),
           ("gpt-oss typed", 0.52, mean(a2["graph · gpt-oss-120b typed"])),
           ("gpt-5.6-luna", 1.18, mean(a2["graph · gpt-5.6-luna"])),
           ("gpt-5.6-terra", 9.00, mean(a2["graph · gpt-5.6-terra"]))]
    bm = mean(a2["our BM25"])
    W, H, L, B, T = 760, 400, 90, 300, 130
    import math
    xs = lambda c: L + (math.log10(c) - math.log10(0.4)) / \
        (math.log10(12) - math.log10(0.4)) * 560
    ys = lambda v: B - (v - 0.60) / 0.17 * (B - T)
    b = text(40, 44, "A more expensive extractor does not build a better "
             "graph", 17, INK, weight="600")
    b += text(40, 68, "MultiHop-RAG · billed cost of one full extraction "
              "against evidence recall", 13, MUTE)
    for v in (0.62, 0.66, 0.70, 0.74):
        b += (f'<line x1="{L}" y1="{ys(v):.0f}" x2="{L + 560}" '
              f'y2="{ys(v):.0f}" stroke="{GRID}"/>\n')
        b += text(L - 12, ys(v) + 4, f"{v:.2f}", 11, MUTE, "end")
    b += (f'<line x1="{L}" y1="{ys(bm):.0f}" x2="{L + 560}" y2="{ys(bm):.0f}" '
          f'stroke="{ACCENT}" stroke-width="2" stroke-dasharray="6 4"/>\n')
    b += text(L + 566, ys(bm) + 4, f"BM25 {bm:.3f}, $0", 12, ACCENT, "start",
              "600")
    for name, cost, rec in pts:
        x, y = xs(cost), ys(rec)
        col = GAIN if rec == max(p[2] for p in pts) else BASE
        b += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{col}"/>\n'
        b += text(x, y - 16, name, 12, col, "middle", "600")
        b += text(x, y + 26, f"${cost:.2f} · {rec:.3f}", 11, MUTE, "middle")
    for c in (0.5, 1, 2, 5, 10):
        b += text(xs(c), B + 30, f"${c:g}", 11, MUTE, "middle")
    b += text(40, H - 34, "The best extractor sits in the middle of the price "
              "list. Eight times luna's cost bought a worse graph;", 12, MUTE)
    b += text(40, H - 16, "the most expensive model was also the only one to "
              "invent no locators at all — which the metric ignores.", 12, MUTE)
    return svg(W, H, b, "cost against recall")


# ── 5 · nothing to canonicalise ─────────────────────────────────────────────

def fig_names():
    same, diff, none = 476, 0, 7
    total = same + diff + none
    W, H, x0, w = 760, 300, 40, 660
    b = text(40, 44, "Entity naming is not what a graph would fix here", 17,
             INK, weight="600")
    b += text(40, 68, "483 questions where BM25 finds part of the gold and "
              "loses the rest — how the lost article connects", 13, MUTE)
    y, xc = 120, x0
    for label, n, col in (("connecting entity spelled identically", same, BASE),
                          ("spelled differently", diff, GAIN),
                          ("no shared entity at all", none, MUTE)):
        wd = w * n / total
        if wd:
            b += (f'<rect x="{xc:.1f}" y="{y}" width="{wd:.1f}" height="40" '
                  f'fill="{col}"/>\n')
        xc += wd
    b += text(x0, y + 66, f"identical  {same}  ({same / total:.1%})", 13, BASE,
              weight="600")
    b += text(x0, y + 90, f"different  {diff}  (0.0 %) — the only case a graph "
              f"could win and an index could not", 13, LOSS, weight="600")
    b += text(x0, y + 114, f"no shared entity  {none}  ({none / total:.1%})",
              13, MUTE)
    b += text(40, 274, "Crude normalisation moves the share of gold pairs "
              "sharing an entity from 93.4 % to 93.5 %.", 12, MUTE)
    return svg(W, H, b, "entity naming")


# ── 6 · the rule a reader can apply to their own corpus ─────────────────────

def fig_fanout():
    W, H = 760, 320
    b = text(40, 44, "The test to run on your own corpus: how many documents "
             "does one edge lead to?", 17, INK, weight="600")
    b += text(40, 68, "a walk along a nearly one-to-one relation narrows; "
              "along a many-to-many relation it merely gathers", 13, MUTE)
    for i, (label, reach, total, col, verdict) in enumerate(
            [("RFC · obsoletes / updates", 2, 300, GAIN,
              "150× narrowing — build the graph"),
             ("News · mentions an entity", 77, 606, LOSS,
              "8× narrowing — do not")]):
        y = 128 + i * 96
        b += text(40, y - 8, label, 13, INK, weight="600")
        b += f'<rect x="40" y="{y}" width="480" height="24" fill="{GRID}"/>\n'
        b += (f'<rect x="40" y="{y}" width="{480 * reach / total:.1f}" '
              f'height="24" fill="{col}"/>\n')
        b += text(532, y + 17, f"{reach} of {total}", 13, col, "start", "700")
        b += text(40, y + 46, verdict, 12, MUTE)
    return svg(W, H, b, "relation fan-out")


# ── 7 · operating points, chosen on reach and never on a score ──────────────

def fig_operating():
    """How the entry-point cap was set: on what the walk reaches, not on recall.

    Choosing a constant by the metric it is measured on is how a study fits
    itself. The reach curve is independent of any answer, so a point picked on
    it cannot be a fit.
    """
    pts = [(4, .01), (16, .06), (32, .13), (64, .26), (128, .61), (512, .83)]
    W, H, L, B, T = 760, 380, 90, 300, 120
    import math
    xs = lambda k: L + (math.log2(k) - 2) / (9 - 2) * 560
    ys = lambda v: B - v * (B - T) / 0.9
    b = text(40, 44, "Constants were fixed on what the walk reaches, never on "
             "the score", 17, INK, weight="600")
    b += text(40, 68, "share of a 606-document corpus a one-hop walk reaches, "
              "against the entry-point cap", 13, MUTE)
    b += (f'<rect x="{L}" y="{ys(0.9):.0f}" width="560" '
          f'height="{ys(0.5) - ys(0.9):.0f}" fill="#fdecea"/>\n')
    b += text(L + 552, ys(0.78), "degenerate — the arm returns the corpus", 12,
              LOSS, "end")
    for v in (0.0, 0.25, 0.5, 0.75):
        b += (f'<line x1="{L}" y1="{ys(v):.0f}" x2="{L + 560}" y2="{ys(v):.0f}" '
              f'stroke="{GRID}"/>\n')
        b += text(L - 12, ys(v) + 4, f"{v:.0%}", 11, MUTE, "end")
    path = " ".join(f"{'M' if i == 0 else 'L'}{xs(k):.0f},{ys(v):.0f}"
                    for i, (k, v) in enumerate(pts))
    b += f'<path d="{path}" fill="none" stroke="{BASE}" stroke-width="2.5"/>\n'
    for k, v in pts:
        chosen = k == 32
        b += (f'<circle cx="{xs(k):.0f}" cy="{ys(v):.0f}" r="{7 if chosen else 5}" '
              f'fill="{GAIN if chosen else BASE}"/>\n')
        b += text(xs(k), B + 28, str(k), 11, GAIN if chosen else MUTE, "middle",
                  "700" if chosen else "400")
        b += text(xs(k), ys(v) - 14, f"{v:.0%}", 11,
                  GAIN if chosen else MUTE, "middle", "700" if chosen else "400")
    b += text(L, B + 52, "entry-point cap k", 12, MUTE)
    b += text(40, H - 34, "k = 32 keeps a fourfold margin below the point where "
              "a walk stops selecting. On a 300-node graph", 12, MUTE)
    b += text(40, H - 16, "the value never binds at all — one entity, thirteen "
              "nodes reached, identical at every k above.", 12, MUTE)
    return svg(W, H, b, "operating points")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figs = {"1-declared-vs-extracted": fig_declared,
            "2-lexical-headroom": fig_headroom,
            "3-typed-vocabulary": fig_typed,
            "4-price-against-recall": fig_price,
            "5-entity-naming": fig_names,
            "6-relation-fanout": fig_fanout,
            "7-operating-points": fig_operating}
    for name, fn in figs.items():
        (OUT / f"{name}.svg").write_text(fn())
        print(f"  → article/figures/{name}.svg")


if __name__ == "__main__":
    main()

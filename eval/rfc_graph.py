"""
A graph over the RFC corpus, built from its own structure.

No model is called. The series states its relations itself — `Updates:` and
`Obsoletes:` in the header, and a citation every time one document names
another by number — so a graph exists here for free, and the question of
whether a graph helps can be answered before anyone pays to extract one.

That order matters. If the free structural graph does not move the multihop
class, an extracted one has to explain why it would, and the honest moment to
find that out is before the extraction bill, not after.

    python eval/rfc_graph.py

Three relations, and they are not equally strong:

    obsoletes / updates   asserted by the series in the header — the answer key
    cites                 one document names another; a "see also", not a claim

Both are kept and labelled, because a walk that treats a citation as an
assertion would answer "what replaced this" with whatever the document
happened to mention.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from yait_byheart.graph import Graph          # noqa: E402

CACHE = HERE / "data" / "rfc"
EDGES = HERE / "data" / "rfc_edges.json"
OUT = HERE / "data" / "rfc.graph.jsonl"

_MENTION = re.compile(r"\bRFC\s*(\d{1,5})\b", re.IGNORECASE)
_SECTION = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$", re.MULTILINE)


def node(number: int) -> str:
    return f"RFC {number}"


def section_of(text: str, position: int) -> str:
    """Which section a character offset falls in — the locator for an edge."""
    last = "front"
    for m in _SECTION.finditer(text):
        if m.start() > position:
            break
        last = f"{m.group(1)} {m.group(2).strip()}"[:60]
    return last


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    alias_path = OUT.with_suffix(".aliases" + OUT.suffix)
    if alias_path.exists():
        alias_path.unlink()

    key = json.loads(EDGES.read_text())
    held = set(key["documents"])
    g = Graph(OUT)
    counts = Counter()

    # 1. what the series asserts about itself
    declared = []
    for src, relation, dst in key["edges_inside"]:
        declared.append({
            "s": node(src), "p": relation, "o": node(dst),
            "src": f"RFC {src} §front", "c": 1.0,
            # An assertion by the series, not by a reader of it — the strongest
            # claim in the corpus and the one the answer key is made of.
            "rank": "preferred",
        })
        counts[relation] += 1
    g.add(declared)

    # 2. what one document says about another, in the body
    cited = []
    for number in sorted(held):
        path = CACHE / f"rfc{number}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        seen: "set[int]" = set()
        for m in _MENTION.finditer(text):
            other = int(m.group(1))
            if other == number or other not in held or other in seen:
                continue
            seen.add(other)
            # The quote is the sentence the citation sits in, trimmed. It is
            # what makes an edge someone else built checkable at all.
            start = max(0, m.start() - 90)
            quote = re.sub(r"\s+", " ", text[start:m.end() + 90]).strip()
            cited.append({
                "s": node(number), "p": "cites", "o": node(other),
                "src": f"RFC {number} §{section_of(text, m.start())}",
                "q": quote, "c": 0.6,
            })
            counts["cites"] += 1
    g.add(cited)

    man = g.manifest()
    print(f"{man['edges']} edges over {man['entities']} documents")
    for relation, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {relation:<12}{n:>7}")
    print(f"  with a quote{man['with_quote']:>7}")
    print(f"\n→ {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")

    # A shape check: the chains the aggregate questions ask for must be walkable.
    print("\nchains the graph can walk:")
    for start in ("RFC 2068", "RFC 2246"):
        chain, cur = [start], start
        while True:
            # who obsoleted this one — the reverse reading
            back = [e["s"] for e in g.edges_of(cur, "in") if e["p"] == "obsoletes"]
            if not back or back[0] in chain:
                break
            cur = back[0]
            chain.append(cur)
        print(f"  {' ← '.join(chain)}")


if __name__ == "__main__":
    main()

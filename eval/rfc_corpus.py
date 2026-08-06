"""
The phase-0 corpus: a densely cross-referenced slice of the RFC series.

Chosen for one property almost no corpus has — a **ground-truth edge set that
came with it**. Every RFC declares what it `Updates:` and `Obsoletes:` in its
header and cites others by number in its body, so extraction quality can be
scored against links nobody had to annotate. It is also public domain, so the
whole bench is reproducible by anyone, and it is deeply cross-document, which
is the property a multi-hop question needs to exist at all.

The subset is defined by an algorithm rather than by taste: start from a few
hubs and walk the citation graph, always taking the most-cited document not
yet held. Same seeds, same corpus, on any machine.

    python eval/rfc_corpus.py --target 300

Downloads are cached, so a second run costs nothing and an interrupted one
resumes. Be polite to rfc-editor.org: one request at a time, with a pause.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yait_byheart.knowledge import Knowledge

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data" / "rfc"
UA = "byheart-bench/0.1 (research; https://github.com/yaitio/byheart)"

# Hubs, one per area, so the walk cannot collapse into a single subject:
# HTTP semantics, TLS, DNS, URI syntax, IMF (email), JSON, OAuth, BGP.
SEEDS = [9110, 8446, 1035, 3986, 5322, 8259, 6749, 4271]

_MENTION = re.compile(r"\bRFC\s*(\d{1,5})\b", re.IGNORECASE)
_HEADER_LINK = re.compile(r"^(Updates|Obsoletes):\s*([\d,\s]+)", re.MULTILINE)


# ── fetching ─────────────────────────────────────────────────────────────────

def fetch(number: int, pause: float = 0.34) -> "str | None":
    """One RFC as text, cached on disk. ``None`` when it does not exist."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"rfc{number}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")

    url = f"https://www.rfc-editor.org/rfc/rfc{number}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", errors="replace")
    except Exception:
        # Gaps in the series are normal — plenty of numbers were never issued
        # or are not available as text. A miss is data, not a failure.
        (CACHE / f"rfc{number}.missing").touch()
        return None
    finally:
        time.sleep(pause)
    path.write_text(body, encoding="utf-8")
    return body


def known_missing(number: int) -> bool:
    return (CACHE / f"rfc{number}.missing").exists()


# ── the citation graph ───────────────────────────────────────────────────────

def mentions(text: str, exclude: int) -> "Counter[int]":
    out = Counter(int(m) for m in _MENTION.findall(text))
    out.pop(exclude, None)
    return out


def declared_links(number: int, text: str) -> "list[tuple[int, str, int]]":
    """
    The header's own edges: ``(from, relation, to)``.

    This is the answer key for extraction. It is deliberately only the
    header — a body citation means "see also" and is not a claim about
    anything, while `Updates:` and `Obsoletes:` are assertions the series
    itself makes and can be checked against.
    """
    head = text[:4000]                       # the block before the abstract
    edges = []
    for relation, numbers in _HEADER_LINK.findall(head):
        for n in re.findall(r"\d+", numbers):
            edges.append((number, relation.lower(), int(n)))
    return edges


def walk(seeds: "list[int]", target: int, pause: float) -> "dict[int, str]":
    """
    Breadth-first over citations, always taking the most-cited document next.

    Taking the most-cited rather than the next in a queue is what keeps the
    corpus dense: a queue would wander outward into documents nothing else
    refers to, and a question spanning two of those has no reason to exist.
    """
    held: "dict[int, str]" = {}
    frontier: "Counter[int]" = Counter()

    for n in seeds:
        text = fetch(n, pause)
        if text:
            held[n] = text
            frontier.update(mentions(text, n))

    while len(held) < target:
        for n, _ in frontier.most_common():
            if n in held or known_missing(n):
                frontier.pop(n, None)
                continue
            break
        else:
            print(f"  frontier exhausted at {len(held)} documents")
            break

        n = frontier.most_common(1)[0][0]
        frontier.pop(n, None)
        text = fetch(n, pause)
        if not text:
            continue
        held[n] = text
        frontier.update(mentions(text, n))
        if len(held) % 25 == 0:
            print(f"  {len(held)}/{target} held, frontier {len(frontier)}")
    return held


# ── chunking ─────────────────────────────────────────────────────────────────

_SECTION = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$", re.MULTILINE)


def chunk(number: int, text: str, size: int = 900) -> "list[dict]":
    """
    Passages of about ``size`` characters, each knowing where it came from.

    Split on section headings first and only then on length, so a passage is
    a piece of one section rather than a window that happens to straddle two.
    The locator is what a graph edge would point at later, and what a wrong
    answer is checked against, so it names the section and not just the file.
    """
    cuts = [(m.start(), m.group(1), m.group(2).strip())
            for m in _SECTION.finditer(text)]
    spans = []
    if cuts:
        head = text[:cuts[0][0]]
        if head.strip():
            spans.append(("front", head))
        for (start, num, title), nxt in zip(cuts, cuts[1:] + [(len(text), "", "")]):
            spans.append((f"{num} {title}"[:60], text[start:nxt[0]]))
    else:
        spans.append(("full", text))

    out = []
    for label, body in spans:
        body = re.sub(r"\n{3,}", "\n\n", body).strip()
        if not body:
            continue
        for i in range(0, len(body), size):
            piece = body[i:i + size].strip()
            if len(piece) < 80 or _furniture(piece):
                continue
            out.append({"text": piece,
                        "source": f"RFC {number} §{label}",
                        "rfc": number, "section": label})
    return out


_LEADERS = re.compile(r"\.{4,}")


def _furniture(piece: str) -> bool:
    """
    Whether a passage is apparatus rather than content.

    A table of contents and an index answer every question a little and none
    of them well: they carry the vocabulary of the whole document, so they
    rank high against almost any query while containing no statement to
    retrieve. Left in, they take the top slots away from the section that
    holds the answer — visible in the first smoke run, where a query about
    status codes returned §15.5.14 and then the informative-references list.

    Two signals, both cheap. Dot leaders are what a contents line is made of.
    A low share of letters is what a table of numbers looks like.
    """
    if len(_LEADERS.findall(piece)) >= 3:
        return True
    letters = sum(c.isalpha() for c in piece)
    return letters / max(1, len(piece)) < 0.55


# ── entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=300)
    ap.add_argument("--pause", type=float, default=0.34,
                    help="seconds between requests to rfc-editor.org")
    ap.add_argument("--out", default=str(HERE / "data" / "rfc.db"))
    args = ap.parse_args()

    print(f"walking the citation graph from {len(SEEDS)} seeds "
          f"to {args.target} documents")
    held = walk(SEEDS, args.target, args.pause)

    edges = [e for n, t in held.items() for e in declared_links(n, t)]
    inside = [e for e in edges if e[2] in held]

    store = Knowledge(args.out)
    total = 0
    for n, text in sorted(held.items()):
        total += store.add(chunk(n, text))

    key = HERE / "data" / "rfc_edges.json"
    key.write_text(json.dumps(
        {"documents": sorted(held), "edges": edges, "edges_inside": inside},
        indent=1), encoding="utf-8")

    chars = sum(len(t) for t in held.values())
    print(f"\n{len(held)} documents, {chars/1e6:.1f} M characters")
    print(f"{total} passages → {args.out} ({Path(args.out).stat().st_size/1e6:.1f} MB)")
    print(f"{len(edges)} declared edges, {len(inside)} of them inside the "
          f"corpus → {key.name}")


if __name__ == "__main__":
    main()

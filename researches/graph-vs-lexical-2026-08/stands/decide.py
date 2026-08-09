"""
Two measurements that decide whether a graph is worth building on your corpus.

Run this before paying for an extraction pass. Neither number needs a model and
neither needs a graph you have not built yet — the second one can be estimated
from any edge list, including a hand-made sample of a few hundred.

    python stands/decide.py --corpus passages.jsonl --questions q.jsonl
    python stands/decide.py ... --edges my_edges.jsonl      # adds fan-out

Input formats, one JSON object per line:

    passages.jsonl   {"text": "...", "source": "doc17#p3"}
    q.jsonl          {"question": "...", "evidence": ["doc17#p3", "doc4#p1"]}
    my_edges.jsonl   {"s": "...", "p": "...", "o": "...", "src": "doc17#p3"}

**One — your lexical ceiling.** The share of questions plain BM25 already
answers at least partly. A graph can only occupy what lexical ranking has left,
so if this is high there is nothing to occupy. Measured on the news corpus in
this study: 99.1 %, and that was the whole story.

**Two — your fan-out.** How many documents one edge leads to, as a share of the
corpus. A walk along a nearly one-to-one relation narrows and lands on the
answer; along a many-to-many relation it gathers and hands you a ranking
problem, which is the problem an inverted index already solves. Measured here:
RFC 2 documents of 300, news 77 of 606.

This is a recipe over the library's primitives, not a shipped one-call feature.
It is short on purpose — you should be able to read it and disagree with it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from yait_byheart import Graph, Knowledge          # noqa: E402


def rows(path: Path):
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            yield json.loads(line)


def doc_of(source: str) -> str:
    """Everything before the first `#` is the document. Adjust if yours differ."""
    return source.split("#")[0]


def lexical_ceiling(corpus: Path, questions: Path, k: int) -> None:
    import tempfile
    store = Knowledge(Path(tempfile.mkdtemp()) / "c.db")
    docs = list(rows(corpus))
    store.add(docs)
    qs = list(rows(questions))
    part, whole = [], []
    for q in qs:
        gold = {doc_of(e) for e in q["evidence"]}
        # k *documents*, not k passages: ask for more and collapse, or the
        # baseline is understated by however many passages share a document.
        got = []
        for d in store.search(q["question"], k=k * 8):
            doc = doc_of(d["source"])
            if doc not in got:
                got.append(doc)
            if len(got) >= k:
                break
        got = set(got)
        hit = len(gold & got) / len(gold) if gold else 0.0
        part.append(hit > 0)
        whole.append(hit >= 1.0)
    p, w = statistics.mean(part), statistics.mean(whole)
    print(f"  corpus: {len(docs)} passages · questions: {len(qs)} · top-{k}\n")
    print(f"  BM25 finds at least one gold document   {p:>6.1%}")
    print(f"  BM25 finds every gold document          {w:>6.1%}")
    verdict = ("nothing left for a graph to occupy" if p > 0.95 else
               "some room — worth measuring fan-out next" if p > 0.85 else
               "lexical search is weak here; a graph has room")
    print(f"\n  → {verdict}")
    return p


def fanout(edges: Path, questions: Path, k: int) -> None:
    """
    How much of the corpus a walk reaches from a real question.

    Not the median entity — that is a leaf. Seventy per cent of extracted
    entities appear in exactly one document, so a median over all of them
    reports 1 and recommends building the graph on a corpus where the walk
    actually reaches an eighth of everything. The quantity that matters is what
    the walk reaches from the entities a *question* matches, which is the path
    retrieval takes.
    """
    import tempfile
    gp = Path(tempfile.mkdtemp()) / "g.jsonl"
    gp.write_text("")
    g = Graph(gp)
    g.add(list(rows(edges)))
    under = defaultdict(set)
    for e in g:
        d = doc_of(e.get("src", ""))
        if d:
            under[e["s"]].add(d)
            under[e["o"]].add(d)
    total = len({doc_of(e.get("src", "")) for e in g if e.get("src")})
    reach = []
    for q in list(rows(questions))[:200]:
        seed = g.mentions(q["question"])
        seen = set(seed)
        for ent in seed:
            seen |= g.neighbours(ent, hops=1)
        docs = set()
        for ent in seen:
            docs |= under.get(ent, set())
        reach.append(len(docs))
    if not reach or not total:
        print("  no locators on the edges — cannot measure fan-out")
        return
    med = statistics.median(reach)
    print(f"\n  graph: {len(g)} edges · {len(g._nodes())} nodes · "
          f"{total} documents\n")
    print(f"  documents a walk reaches, median         {med:>6.0f}")
    print(f"  as a share of the corpus                 {med / total:>6.1%}")
    print(f"  narrowing factor                         {total / max(med, 1):>6.0f}×")
    verdict = ("build the graph — an edge lands you on the answer"
               if med / total < 0.03 else
               "borderline — measure retrieval before committing"
               if med / total < 0.08 else
               "do not build it — the walk gathers rather than narrows")
    print(f"\n  → {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--edges", type=Path)
    ap.add_argument("-k", type=int, default=10,
                    help="units an arm returns — use your real answer budget")
    a = ap.parse_args()
    print("\nDoes a graph earn its place on this corpus?\n")
    lexical_ceiling(a.corpus, a.questions, a.k)
    if a.edges:
        fanout(a.edges, a.questions, a.k)
    else:
        print("\n  (pass --edges to measure fan-out; a sample of a few hundred "
              "edges is enough)")
    print()


if __name__ == "__main__":
    main()

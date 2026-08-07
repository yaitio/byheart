"""
Phase 4: does a paid middle layer beat the free one, and is the graph what
does the work?

Four arms over the same corpus, the same questions and the same top-k, with
one thing changing at a time:

    baseline            plain lexical retrieval
    graph               walk + widening into the graph's own community
    graph + summaries   the same, but the question chooses documents inside
                        the community by their summary before passages are
                        ranked
    clusters + summaries  the same middle layer, over clusters formed by
                        content similarity instead of by declared relations —
                        the graph removed, everything else held

The last arm is the one that matters. Widening works; whether the *graph* is
what makes it work is a separate question, and answering it needs a clustering
that costs the same and knows nothing about `Obsoletes:`. Agglomerative
clustering over the document summaries gives that, at the same sizes, with no
model call of its own.

Summaries are written by an outside model in `summarise.py` — the questions
here were written by hand and by the same author, so a descriptor written here
would be contaminated in a way that looks, in the numbers, exactly like a
descriptor that works.

    python eval/run_phase4.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                  # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge         # noqa: E402
from yait_byheart.memory import BM25, _scores             # noqa: E402

STORE = HERE / "data" / "rfc.db"
GRAPH = HERE / "data" / "rfc.graph.jsonl"
SUMS = HERE / "data" / "rfc_summaries.jsonl"
QUESTIONS = HERE / "data" / "rfc_questions.json"


def recall(found, gold) -> float:
    return len(set(found) & set(gold)) / len(gold) if gold else 0.0


def rank(pool, query, k=10) -> list:
    if not pool:
        return []
    index = BM25().fit([d["text"] for d in pool])
    scores = _scores(index, query)
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    return [pool[i] for i in order[:k] if scores[i] > 0]


# ── the middle layer ─────────────────────────────────────────────────────────

class Middle:
    """
    Documents chosen by their summary, then passages chosen inside them.

    A community can hold twenty-eight documents and several thousand
    passages; a broad question ranked against all of them buries the sections
    that answer it. This puts one step between: match the question against the
    summaries of the documents in scope, keep the best few, and rank only
    their passages.
    """

    def __init__(self, knowledge, groups, summaries, per_group: int = 4):
        self.by_doc = defaultdict(list)
        for d in knowledge:
            self.by_doc[str(d.get("source", "")).split(" §")[0]].append(d)
        self.groups = groups
        self.summaries = summaries
        self.per_group = per_group
        self._index = {}

    def _group_index(self, gi: int):
        if gi not in self._index:
            docs = [d for d in self.groups[gi] if d in self.summaries]
            self._index[gi] = (docs,
                               BM25().fit([self.summaries[d] for d in docs])
                               if docs else None)
        return self._index[gi]

    def pick(self, gi: int, query: str, k: int) -> list:
        docs, index = self._group_index(gi)
        if not docs:
            return []
        scores = _scores(index, query)
        order = sorted(range(len(docs)), key=lambda i: -scores[i])
        chosen = [docs[i] for i in order[:self.per_group] if scores[i] > 0]
        pool = [p for d in chosen for p in self.by_doc.get(d, [])]
        return rank(pool, query, k)


def which_group(source: str, groups) -> "int | None":
    for i, group in enumerate(groups):
        if any(str(source).startswith(e) for e in group):
            return i
    return None


def similarity_clusters(summaries: dict, sizes: "list[int]") -> "list[set[str]]":
    """
    Clusters of documents that read alike, with no graph involved.

    Agglomerative over BM25 similarity between summaries, stopped when the
    cluster-size profile matches the graph's — so the comparison is between
    *what forms a group*, not between how many groups there are or how big.
    """
    docs = sorted(summaries)
    index = BM25().fit([summaries[d] for d in docs])
    sim = [[0.0] * len(docs) for _ in docs]
    for i, d in enumerate(docs):
        row = _scores(index, summaries[d])
        top = max(row) or 1.0
        for j, v in enumerate(row):
            sim[i][j] = v / top
    parent = list(range(len(docs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = sorted(((sim[i][j], i, j)
                    for i in range(len(docs)) for j in range(i + 1, len(docs))),
                   reverse=True)
    target = len(sizes)
    ceiling = max(sizes) if sizes else len(docs)
    # Single-link agglomeration chains: without a ceiling one merge sequence
    # absorbs almost everything and the rest stay singletons — measured, 24
    # documents in one cluster and thirty-three alone. A cap at the largest
    # graph community keeps the size profiles comparable, so what is being
    # compared is *what forms a group*, not how big groups are allowed to be.
    size = {i: 1 for i in range(len(docs))}
    groups = len(docs)
    for _, i, j in pairs:
        if groups <= target:
            break
        ri, rj = find(i), find(j)
        if ri == rj or size[ri] + size[rj] > ceiling:
            continue
        parent[ri] = rj
        size[rj] += size[ri]
        groups -= 1
    out = defaultdict(set)
    for i, d in enumerate(docs):
        out[find(i)].add(d)
    return sorted(out.values(), key=len, reverse=True)


# ── running ──────────────────────────────────────────────────────────────────

def main() -> None:
    questions = json.loads(QUESTIONS.read_text())["dev"]
    store, graph = Knowledge(STORE), Graph(GRAPH)
    summaries = {}
    if SUMS.exists():
        for line in SUMS.open():
            try:
                row = json.loads(line)
                summaries[row["doc"]] = row["summary"]
            except Exception:
                pass
    print(f"{len(questions)} questions · {len(summaries)} document summaries\n")

    rels = ("obsoletes", "updates")
    groups = graph.communities(relations=rels)
    walk = Corpus(store, graph, hops=1, relations=rels, communities=True)
    mid_graph = Middle(store, groups, summaries)
    clusters = similarity_clusters(summaries, [len(g) for g in groups]) \
        if summaries else []
    mid_clust = Middle(store, clusters, summaries)

    # The walk is held constant across every arm that has a graph, so the only
    # thing changing is what happens *after* the question has landed in a
    # subject area: rank all of its passages, or choose documents by their
    # summary first. Comparing walk+widening against summaries-without-a-walk
    # would move two things at once — which the first version of this file did,
    # and its multihop column showed it.
    walk_only = Corpus(store, graph, hops=1, relations=rels, communities=False)

    def with_middle(middle, group_source, use_walk: bool = True):
        def arm(q):
            found = (walk_only.search(q, k=10) if use_walk
                     else store.search(q, k=10))
            seen = {d.get("source") for d in found}
            extra = []
            gi = next((g for g in (group_source(d["source"]) for d in found)
                       if g is not None), None)
            if gi is not None:
                extra = [d for d in middle.pick(gi, q, 10)
                         if d.get("source") not in seen]
            return [d["source"] for d in (found + extra)[:20]]
        return arm

    arms = {
        "baseline": lambda q: [d["source"] for d in store.search(q, k=10)],
        "walk only":
            lambda q: [d["source"] for d in walk_only.search(q, k=10)],
        "walk + widening (free)":
            lambda q: [d["source"] for d in walk.search(q, k=10)],
    }
    if summaries:
        arms["walk + summaries (paid)"] = with_middle(
            mid_graph, lambda s: which_group(s, groups))
        arms["walk + summaries, clusters not graph"] = with_middle(
            mid_clust, lambda s: which_group(s, clusters))
        arms["summaries, no walk"] = with_middle(
            mid_graph, lambda s: which_group(s, groups), use_walk=False)

    base = None
    print(f"{'arm':<34}{'aggr/hand':>10}{'multihop':>10}{'local':>8}"
          f"{'vs base':>10}{'s':>6}")
    for name, arm in arms.items():
        t0 = time.time()
        scored = {q["id"]: recall(arm(q["question"]), q["evidence"])
                  for q in questions}
        if base is None:
            base = scored
        by = defaultdict(list)
        for q in questions:
            by[(q["class"], q["origin"])].append(scored[q["id"]])
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: scored[i] >= 1.0 for i in scored}, quiet=True)
        print(f"{name:<34}{statistics.mean(by[('aggregate','hand')]):>10.3f}"
              f"{statistics.mean(by[('multihop','edge')]):>10.3f}"
              f"{statistics.mean(by[('local','hand')]):>8.3f}"
              f"{p['only_B']:>5}–{p['only_A']:<4}{time.time()-t0:>6.0f}")

    if clusters:
        print(f"\ncluster sizes  graph {[len(g) for g in groups[:8]]}")
        print(f"               content {[len(c) for c in clusters[:8]]}")


if __name__ == "__main__":
    main()

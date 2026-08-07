"""
LOCOMO: RAG against graph against hybrid, on a conversation with no structure.

Everything measured before this ran on a corpus that declared its own
relations, so the edges were exact and free. This is the other case — ten
conversations, nothing declared, a graph extracted by a model — and it is the
one that decides whether any of the earlier result generalises.

    python eval/run_locomo.py

The classes are LOCOMO's own, and they differ in exactly the way that matters:

    cat 1   n=282   95 % of questions need turns from more than one session
    cat 2   n=321    9 %
    cat 3   n= 92   34 %, but they are inference questions — "would she likely
                    have Dr. Seuss on her shelf" — where the vocabulary of the
                    question appears nowhere in the evidence. That is the case
                    a dense retriever was measured to help with (+0.037 where a
                    question shares little vocabulary, 3.2 sigma) and a graph
                    has no claim on.
    cat 4   n=841    0 %, recall already 0.92 — the control. A graph must not
                    damage it.

Category 1 is the graph's class and category 4 is the guard. Reporting a mean
over all four would hide both.

recall@10 needs no model: LOCOMO annotates which turns support each answer, so
this whole comparison is free to run and free to repeat.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                  # noqa: E402
from run_anchor import load, turns_of, segments, SEED      # noqa: E402
from yait_byheart.memory import BM25, _scores              # noqa: E402

LOCOMO = HERE / "data" / "locomo10.json"
EDGES = HERE / "data" / "locomo_edges.jsonl"
STRONG = HERE / "data" / "locomo_edges_strong.jsonl"
K = 10


def graph_of(conv_index: int, path=None):
    """Extracted edges for one conversation, as an in-memory index."""
    by_subject = defaultdict(list)
    tokens = defaultdict(set)
    from yait_byheart.memory import _stem, _W
    n = 0
    path = path or EDGES
    if not path.exists():
        return by_subject, tokens, 0
    for line in path.open(encoding="utf-8"):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("conv") != conv_index:
            continue
        for e in row.get("edges", []):
            by_subject[e["s"].lower()].append(e)
            n += 1
            for name in (e["s"], e["o"], e["p"].replace("_", " ")):
                for word in _W.findall(str(name).lower()):
                    tokens[_stem(word)].add(e["s"].lower())
    return by_subject, tokens, n


def rank(pool, query, k=K):
    index = BM25().fit([p["text"] for p in pool])
    scores = _scores(index, query)
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    return [pool[i] for i in order[:k] if scores[i] > 0]


def arm_rag(pool, graph, query, k=K):
    return rank(pool, query, k)


def arm_graph(pool, graph, query, k=K):
    """
    Turns the extracted edges point at, ranked by how well they answer.

    An edge's locator is a turn id, which is the unit LOCOMO grades against,
    so the graph selects turns directly rather than passages. The question's
    words pick subjects; those subjects' edges name turns; the passages
    holding them are ranked and returned.
    """
    by_subject, tokens, _ = graph
    from yait_byheart.memory import _stem, _W
    subjects = set()
    for word in _W.findall(query.lower()):
        subjects |= tokens.get(_stem(word), set())
    if not subjects:
        return []
    wanted = {e["src"] for s in subjects for e in by_subject.get(s, [])}
    if not wanted:
        return []
    scoped = [p for p in pool if p["turns"] & wanted]
    return rank(scoped, query, k) if scoped else []


def arm_hybrid(pool, graph, query, k=K):
    found = arm_rag(pool, graph, query, k)
    seen = {id(p) for p in found}
    extra = [p for p in arm_graph(pool, graph, query, k) if id(p) not in seen]
    return (found + extra)[:k]


ARMS = {"RAG (segments)": arm_rag,
        "graph (extracted)": arm_graph,
        "hybrid": arm_hybrid}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=300)
    # Restricting to the conversations a stronger extractor covers is the only
    # way to compare extractors rather than corpora.
    ap.add_argument("--convs", default="")
    ap.add_argument("--strong", action="store_true",
                    help="add an arm over edges from the stronger model")
    args = ap.parse_args()

    convs = json.loads(LOCOMO.read_text())
    questions = load()
    if args.convs:
        keep = {int(c) for c in args.convs.split(",")}
        questions = [q for q in questions if q["conv"] in keep]
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for q in questions:
        buckets[(q["conv"], q["category"])].append(q)
    chosen, keys = [], sorted(buckets)
    while len(chosen) < args.n:
        added = 0
        for key in keys:
            if buckets[key] and len(chosen) < args.n:
                chosen.append(buckets[key].pop(rng.randrange(len(buckets[key]))))
                added += 1
        if not added:
            break

    pools = {ci: segments(turns_of(c)) for ci, c in enumerate(convs)}
    graphs = {ci: graph_of(ci) for ci in pools}
    edges = sum(g[2] for g in graphs.values())
    print(f"LOCOMO · {len(chosen)} questions · {edges} extracted edges "
          f"over {len(convs)} conversations\n")
    if not edges:
        print("no extracted edges yet — run eval/extract_locomo.py first")
        return

    arms = dict(ARMS)
    if args.strong:
        strong = {ci: graph_of(ci, STRONG) for ci in pools}
        n_strong = sum(g[2] for g in strong.values())
        print(f"  stronger extractor: {n_strong} edges\n")
        arms["graph (kimi-k2.6)"] = lambda pool, g, q, k=K, _s=strong: None
        arms["hybrid (kimi-k2.6)"] = lambda pool, g, q, k=K, _s=strong: None

    scored = {}
    for name, arm in arms.items():
        per = {}
        for i, q in enumerate(chosen):
            if name.endswith("(kimi-k2.6)"):
                g = strong[q["conv"]]
                fn = arm_hybrid if name.startswith("hybrid") else arm_graph
            else:
                g, fn = graphs[q["conv"]], arm
            got: set = set()
            for p in fn(pools[q["conv"]], g, q["question"]):
                got |= p["turns"]
            ev = set(q["evidence"])
            per[i] = len(ev & got) / len(ev)
        scored[name] = per

    base = scored["RAG (segments)"]
    print(f"  {'arm':<20}{'cat 1':>8}{'cat 2':>8}{'cat 3':>8}{'cat 4':>8}"
          f"{'all':>8}{'vs RAG':>10}")
    for name, per in scored.items():
        by = defaultdict(list)
        for i, q in enumerate(chosen):
            by[q["category"]].append(per[i])
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        cols = "".join(f"{statistics.mean(by[c]):>8.3f}" for c in "1234")
        print(f"  {name:<20}{cols}"
              f"{statistics.mean(per.values()):>8.3f}"
              f"{p['only_B']:>5}–{p['only_A']:<4}")

    print("\n  cat 1 is the graph's class (95 % span sessions), cat 4 the "
          "guard (0 %).\n  A gain on 1 with no loss on 4 is the result worth "
          "having.")


if __name__ == "__main__":
    main()

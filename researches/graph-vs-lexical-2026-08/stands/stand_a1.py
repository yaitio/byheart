"""
A1 — does the walk beat lexical ranking on a graph whose edges are exact?

The RFC series declares its own relations in document headers, so no
extraction error is possible here and whatever the walk does is the walk's
doing. If a graph cannot win on this corpus it is unlikely to win anywhere,
which is why this runs before anything that costs money.

    python eval/stand_a1.py

Three things this stand does that its scratchpad ancestor did not, each after
the ancestor got them wrong:

**Every arm returns the same number of units.** `Corpus.search(q, k)` hands
back up to `2k` by design — the walk is given a budget of its own rather than
the leftovers — so comparing it against a lexical arm capped at `k` measured
volume, not selection. Median 17 units against 10. That is the same confound
this project documented in a competitor (81 turns against 29) and then
committed itself.

**Controls run first and gate the rest.** An oracle handed the annotated
evidence must score ≈1.0 and a noise arm ≈0, or the metric is broken rather
than the system.

**The shape of the graph is printed before any result.** Node count and the
share of the corpus a walk reaches: an arm that keeps most of the corpus
selects nothing, and every number it produces is lexical search wearing a
costume. Not checking this cost weeks.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                    # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge           # noqa: E402

STORE = HERE / "data" / "rfc.db"
GRAPH = HERE / "data" / "rfc.graph.jsonl"
QUESTIONS = HERE / "data" / "rfc_questions.json"
OUT = HERE / "results" / "a1_traversal.md"

UNITS = 10                 # passages every arm returns — one cap, no exceptions
RESERVE = 3                # of those, how many the hybrid keeps for the walk
RELATIONS = ("obsoletes", "updates")
SEED = 20260806


def questions() -> list:
    """
    Everything except the `local` class.

    Those ask about content — "the maximum length of a domain name" — and name
    no document, so a graph has no entry point and correctly scores zero.
    Including them would not measure a failure, it would measure a category
    error, and it would drag every average down by a fifth.
    """
    d = json.loads(QUESTIONS.read_text())
    return [q for q in d["dev"] + d["holdout"] if q["class"] != "local"]


def recall(found, gold) -> float:
    gold = set(gold)
    return len(gold & set(found)) / len(gold) if gold else 0.0


def shape(graph: Graph, corpus: Corpus, qs: list) -> bool:
    """Print what the graph is, and say whether an arm over it can mean anything."""
    nodes = len(graph._nodes())
    ents, reach = [], []
    for q in qs[:60]:
        found = graph.mentions(q["question"])
        seen = set(found)
        for e in found:
            seen |= graph.neighbours(e, hops=1)
        ents.append(len(found))
        reach.append(len(seen) / max(1, nodes))
    share = statistics.median(reach)
    print(f"  graph: {len(graph)} edges over {nodes} nodes")
    print(f"  entry point: {statistics.median(ents):.0f} entities per question")
    print(f"  walk reaches: {share:.0%} of the graph at one hop", end="")
    if share > 0.5:
        print("  ← DEGENERATE: an arm returning the corpus selects nothing")
        return False
    print("  (ok)")
    return True


def main() -> None:
    store, graph = Knowledge(STORE), Graph(GRAPH)
    qs = questions()
    walk = Corpus(store, graph, k=UNITS, hops=1, relations=RELATIONS,
                  communities=False)
    free = Corpus(store, graph, k=UNITS, hops=1, communities=False)
    wide = Corpus(store, graph, k=UNITS, hops=1, relations=RELATIONS,
                  communities=True)

    print(f"A1 · RFC · {len(qs)} questions · every arm returns {UNITS} units\n")
    ok = shape(graph, walk, qs)
    print()

    def lexical(q, n=UNITS):
        return [d["source"] for d in store.search(q["question"], k=n)]

    def added(corpus, q, n):
        """What the walk contributed, over and above the lexical hits."""
        seen = set(lexical(q, UNITS))
        return [d["source"] for d in corpus.search(q["question"], UNITS)
                if d["source"] not in seen][:n]

    def graph_only(corpus):
        # The walk's own picks, padded from lexical when it finds too few, so
        # the arm still returns UNITS and the comparison stays at equal volume.
        def arm(q):
            out = added(corpus, q, UNITS)
            return (out + [s for s in lexical(q) if s not in out])[:UNITS]
        return arm

    def hybrid(corpus):
        def arm(q):
            out = lexical(q, UNITS - RESERVE)
            return (out + added(corpus, q, RESERVE) +
                    [s for s in lexical(q) if s not in out])[:UNITS]
        return arm

    rng = random.Random(SEED)
    sources = [d["source"] for d in store]

    arms = {
        "lexical (BM25)": lexical,
        "GRAPH, asserted relations": graph_only(walk),
        "GRAPH, every relation": graph_only(free),
        f"hybrid ({UNITS - RESERVE}+{RESERVE})": hybrid(wide),
        # Controls. These are not arms; they say whether the ruler is straight.
        "· control: oracle": lambda q: list(q["evidence"])[:UNITS],
        "· control: noise": lambda q: rng.sample(sources, UNITS),
    }

    rows, base = {}, None
    print(f"  {'arm':<28}{'multihop':>10}{'aggregate':>11}{'all':>8}{'vs lex':>10}")
    for name, arm in arms.items():
        per, by = {}, defaultdict(list)
        for i, q in enumerate(qs):
            per[i] = recall(arm(q), q["evidence"])
            by[q["class"]].append(per[i])
        if base is None:
            base = per
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        rows[name] = (statistics.mean(by["multihop"]),
                      statistics.mean(by["aggregate"]),
                      statistics.mean(per.values()),
                      p["only_B"], p["only_A"], p["p"])
        m, a, all_, wb, wa, _ = rows[name]
        print(f"  {name:<28}{m:>10.3f}{a:>11.3f}{all_:>8.3f}{wb:>6}–{wa:<4}")

    oracle = rows["· control: oracle"][2]
    noise = rows["· control: noise"][2]
    good = oracle > 0.95 and noise < 0.05
    print(f"\n  controls: oracle {oracle:.3f} (want ≈1.0), "
          f"noise {noise:.3f} (want ≈0) — {'pass' if good else 'FAIL'}")
    if not good:
        print("  the metric is broken, not the system. Nothing above counts.")
    if not ok:
        print("  the graph is degenerate. Nothing above counts.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# A1 — traversal on a graph with exact edges", "",
             f"RFC · {len(qs)} questions · every arm returns {UNITS} units · "
             f"hybrid reserves {RESERVE} for the walk", "",
             "| arm | multihop | aggregate | all | paired vs lexical | p |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, (m, a, all_, wb, wa, p) in rows.items():
        lines.append(f"| {name} | {m:.3f} | {a:.3f} | {all_:.3f} | "
                     f"{wb}–{wa} | {p:.4f} |")
    lines += ["", f"Controls: oracle {oracle:.3f}, noise {noise:.3f} — "
              f"{'pass' if good else 'FAIL'}.",
              f"Graph shape: {len(graph)} edges, {len(graph._nodes())} nodes."]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\n  → {OUT}")


if __name__ == "__main__":
    main()

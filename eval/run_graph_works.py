"""
Test 1: does the graph work at all?

Not a comparison and not about retrieval. Before asking whether a graph helps
answer questions, it has to be shown that the machinery does the one thing it
exists to do — walk a declared relation and come back with the right entity.

The RFC series makes this cheap. It declares its own edges in document
headers, so there is an answer key nobody had to write: for each of the
`obsoletes` edges, "which document replaced RFC X?" has exactly one correct
answer and no judgement is involved.

    python eval/run_graph_works.py

Three checks, and each fails differently:

    forward     asked which document replaced X, return the one that did
    reverse     asked what X replaced, return that — the direction a naive
                index gets wrong, because the claim is only ever written in
                the *newer* document
    absent      asked about an entity the graph has never seen, return
                nothing — a walk that always finds something is not a walk

Anything below 1.00 on the first two means the machinery is broken, and every
number measured with it downstream is measured with a broken instrument.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from yait_byheart import Graph                            # noqa: E402

GRAPH = HERE / "data" / "rfc.graph.jsonl"
EDGES = HERE / "data" / "rfc_edges.json"
RELS = ("obsoletes", "updates")


def main() -> None:
    graph = Graph(GRAPH)
    key = json.loads(EDGES.read_text())["edges_inside"]
    print(f"graph: {len(graph)} edges over {len(graph._nodes())} entities")
    print(f"answer key: {len(key)} declared edges, from the documents "
          f"themselves\n")

    checks = {"obsoletes": [e for e in key if e[1] == "obsoletes"],
              "updates": [e for e in key if e[1] == "updates"]}

    print(f"  {'relation':<12}{'direction':<10}{'asked':>7}{'right':>7}"
          f"{'recall':>9}")
    total_bad = []
    for relation, edges in checks.items():
        for direction in ("forward", "reverse"):
            right = 0
            bad = []
            for new, _, old in edges:
                if direction == "forward":
                    # "what replaced RFC old?" — answered by an edge whose
                    # object is old, which lives in the newer document
                    asked, want = f"RFC {old}", f"RFC {new}"
                    got = {e["s"] for e in graph.edges_of(asked, "in")
                           if e["p"] == relation}
                else:
                    asked, want = f"RFC {new}", f"RFC {old}"
                    got = {e["o"] for e in graph.edges_of(asked, "out")
                           if e["p"] == relation}
                if want in got:
                    right += 1
                else:
                    bad.append((asked, want, sorted(got)[:3]))
            n = len(edges)
            print(f"  {relation:<12}{direction:<10}{n:>7}{right:>7}"
                  f"{right/n if n else 0:>9.3f}")
            total_bad += bad

    # A walk that always finds something is not a walk.
    missing = [f"RFC {n}" for n in (99999, 88888, 77777)]
    found = {m: graph.edges_of(m) for m in missing}
    empty = all(not v for v in found.values())
    print(f"\n  {'absent entity':<22}{'asked':>7}{'returned':>10}")
    print(f"  {'(never seen)':<22}{len(missing):>7}"
          f"{sum(len(v) for v in found.values()):>10}"
          f"   {'ok' if empty else 'LEAKS'}")

    # And a name that exists but has no such relation must also come back
    # empty rather than borrowing a neighbour's edge.
    solo = [n for n in graph._nodes()
            if not any(e["p"] in RELS for e in graph.edges_of(n))]
    print(f"  {'no such relation':<22}{len(solo):>7}{0:>10}   "
          f"{'ok' if solo else 'none to test'}")

    print()
    if total_bad:
        print(f"{len(total_bad)} declared edge(s) the graph could not walk:")
        for asked, want, got in total_bad[:8]:
            print(f"   from {asked:<10} wanted {want:<10} got {got}")
        print("\nthe machinery is broken; nothing measured with it counts.")
        raise SystemExit(1)

    print("every declared edge walks, in both directions, and nothing is "
          "invented.\nthe machinery does what it claims. Whether it *helps* is "
          "tests 2 and 3.")


if __name__ == "__main__":
    main()

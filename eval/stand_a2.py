"""
A2 — the same walk, on a graph a model extracted rather than a corpus declared.

A1 asks whether the mechanism works when the edges are right. This asks what
survives when they have to be found: 606 news articles extracted by
`gpt-oss-120b` for $0.44, and 816 questions whose evidence is annotated as
three distinct articles, so no single passage can answer one.

    python eval/stand_a2.py

The difference between this table and A1's is the price of extraction, and it
is the only variable between them that matters — both are document corpora,
both sets of questions need several sources, both arms return the same number
of units under the same cap.

Written after the scratchpad version got four things wrong: it re-implemented
the walk instead of calling `Corpus`, it capped the hybrid at `k` so lexical
took every slot and the graph could not contribute by construction, it ran no
controls, and it printed no shape — so a graph reaching 99 % of the corpus
produced a table that read as "the graph adds nothing" when it read nothing at
all.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                    # noqa: E402
from mhrag import load_corpus, load_queries                 # noqa: E402
from stand_a1 import recall, shape                          # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge           # noqa: E402

EDGES = HERE / "data" / "mhrag_edges.jsonl"
GRAPH = HERE / "data" / "mhrag.graph.jsonl"
OUT = HERE / "results" / "a2_extracted.md"

UNITS = 10
RESERVE = 3
SEED = 20260806


def build(pool: list) -> Graph:
    if GRAPH.exists() and GRAPH.stat().st_size:
        return Graph(GRAPH)
    g = Graph(GRAPH)
    rows = [json.loads(l) for l in EDGES.open()]
    g.add([e for r in rows for e in r["edges"]])
    return g


def main() -> None:
    pool = load_corpus()
    title_of = {f"p{i}": p["title"] for i, p in enumerate(pool)}
    graph = build(pool)

    tmp = Path(tempfile.mkdtemp())
    store = Knowledge(tmp / "mhrag.db")
    store.add([{"text": p["text"], "source": f"p{i}"}
               for i, p in enumerate(pool)])

    qs = [q for q in load_queries()["inference_query"]
          if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
    # One stated policy, not two. The scratchpad scored an article the
    # extractor never reached as a miss in one script and dropped it in
    # another, which is why the same run read 3–11 and 3–2. Counted here:
    # coverage is part of what an extracted graph delivers, so a gold article
    # with no edges is a miss, and the shape block below says how many.
    covered = {t for s, t in title_of.items()}
    have = {title_of[e["src"]] for e in graph if e["src"] in title_of}
    print(f"A2 · MultiHop-RAG · {len(qs)} questions · every arm returns "
          f"{UNITS} units")
    print(f"  corpus: {len(pool)} passages over {len(covered)} articles, "
          f"{len(have)} of them reached by at least one edge\n")

    walk = Corpus(store, graph, k=UNITS, hops=1, communities=False)
    wide = Corpus(store, graph, k=UNITS, hops=1, communities=True)
    ok = shape(graph, walk, [{"question": q["query"]} for q in qs])
    print()

    def titles(rows, n):
        out = []
        for r in rows:
            t = title_of.get(r if isinstance(r, str) else r["source"])
            if t and t not in out:
                out.append(t)
            if len(out) >= n:
                break
        return out

    def lexical(q, n=UNITS):
        return titles(store.search(q["query"], k=n * 4), n)

    def added(corpus, q, n):
        seen = set(lexical(q, UNITS))
        got = [d for d in corpus.search(q["query"], UNITS)]
        return [t for t in titles(got, UNITS * 2) if t not in seen][:n]

    def graph_only(corpus):
        def arm(q):
            out = added(corpus, q, UNITS)
            return (out + [t for t in lexical(q) if t not in out])[:UNITS]
        return arm

    def hybrid(corpus):
        def arm(q):
            out = lexical(q, UNITS - RESERVE)
            return (out + added(corpus, q, RESERVE) +
                    [t for t in lexical(q) if t not in out])[:UNITS]
        return arm

    rng = random.Random(SEED)
    all_titles = sorted(covered)
    arms = {
        "lexical (BM25)": lexical,
        "GRAPH (walk)": graph_only(walk),
        f"hybrid ({UNITS - RESERVE}+{RESERVE})": hybrid(wide),
        "· control: oracle": lambda q: [v["title"] for v in q["evidence_list"]
                                        if v.get("title")][:UNITS],
        "· control: noise": lambda q: rng.sample(all_titles, UNITS),
    }

    rows, base = {}, None
    print(f"  {'arm':<26}{'recall':>9}{'fully':>9}{'vs lex':>10}")
    for name, arm in arms.items():
        per = {}
        for i, q in enumerate(qs):
            gold = {v["title"] for v in q["evidence_list"] if v.get("title")}
            per[i] = recall(arm(q), gold)
        if base is None:
            base = per
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        full = sum(1 for v in per.values() if v >= 1.0) / len(per)
        rows[name] = (statistics.mean(per.values()), full,
                      p["only_B"], p["only_A"], p["p"])
        r, f, wb, wa, _ = rows[name]
        print(f"  {name:<26}{r:>9.3f}{f:>9.3f}{wb:>6}–{wa:<4}")

    oracle, noise = rows["· control: oracle"][0], rows["· control: noise"][0]
    good = oracle > 0.95 and noise < 0.05
    print(f"\n  controls: oracle {oracle:.3f} (want ≈1.0), "
          f"noise {noise:.3f} (want ≈0) — {'pass' if good else 'FAIL'}")
    if not good or not ok:
        print("  nothing above counts.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# A2 — traversal on a graph a model extracted", "",
             f"MultiHop-RAG · {len(qs)} inference questions · every arm "
             f"returns {UNITS} articles · hybrid reserves {RESERVE}", "",
             "| arm | recall | fully answered | paired vs lexical | p |",
             "|---|---:|---:|---:|---:|"]
    for name, (r, f, wb, wa, p) in rows.items():
        lines.append(f"| {name} | {r:.3f} | {f:.3f} | {wb}–{wa} | {p:.4f} |")
    lines += ["", f"Controls: oracle {oracle:.3f}, noise {noise:.3f} — "
              f"{'pass' if good else 'FAIL'}.",
              f"Graph: {len(graph)} edges, {len(graph._nodes())} nodes, "
              f"{len(have)}/{len(covered)} articles reached by an edge."]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\n  → {OUT}")


if __name__ == "__main__":
    main()

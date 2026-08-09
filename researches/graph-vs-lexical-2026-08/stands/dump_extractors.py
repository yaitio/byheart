"""
Per-question rows for every extractor variant — the raw the tables need.

`dump_raw.py` covered the arms that existed when it was written: lexical, the
free-vocabulary graph, the controls and the competitor. The typed and stronger-
model graphs came later and were reported from aggregates alone, which is the
practice this study criticises elsewhere in its own documents. This closes
that.

    python stands/dump_extractors.py

One row per (arm, question): what was retrieved, what the gold was, what
overlapped. Writes `raw/a2_extractors_rows.jsonl` and recomputes the table
from it.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from bench import paired                                    # noqa: E402
from mhrag import load_corpus, load_queries                 # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge           # noqa: E402

DATA = REPO / "eval" / "data"
RAW = ROOT / "raw"
UNITS = 10
SEED = 20260806

#: Every extraction of the same 609 articles, with what it cost. The graph
#: file is derived from the edge log deterministically, so the edge log is the
#: artefact kept and the graph is rebuilt if missing.
VARIANTS = [
    ("graph · gpt-oss-120b free", "mhrag_edges.jsonl", "mhrag.graph.jsonl"),
    ("graph · gpt-oss-120b typed", "mhrag_edges_typed.jsonl",
     "mhrag_typed.graph.jsonl"),
    ("graph · gpt-5.6-luna", "mhrag_edges_luna.jsonl", "mhrag_luna.graph.jsonl"),
    ("graph · gpt-5.6-terra", "mhrag_edges_terra.jsonl",
     "mhrag_terra.graph.jsonl"),
]


def recall(found, gold) -> float:
    gold = set(gold)
    return len(gold & set(found)) / len(gold) if gold else 0.0


def build(edges: Path, graph: Path):
    if graph.exists() and graph.stat().st_size:
        return Graph(graph)
    graph.write_text("")
    g = Graph(graph)
    g.add([e for r in (json.loads(l) for l in edges.open()) for e in r["edges"]])
    return g


def main() -> None:
    pool = load_corpus()
    title_of = {f"p{i}": p["title"] for i, p in enumerate(pool)}
    tmp = Path(tempfile.mkdtemp())
    store = Knowledge(tmp / "m.db")
    store.add([{"text": p["text"], "source": f"p{i}"}
               for i, p in enumerate(pool)])
    qs = [q for q in load_queries()["inference_query"]
          if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
    gold_of = lambda q: {v["title"] for v in q["evidence_list"] if v.get("title")}

    def titles(rows, n=UNITS):
        out = []
        for r in rows:
            t = title_of.get(r["source"] if isinstance(r, dict) else r)
            if t and t not in out:
                out.append(t)
            if len(out) >= n:
                break
        return out

    def walk_arm(g):
        c = Corpus(store, g, k=UNITS, hops=1, communities=False)

        def arm(q):
            seen = titles(store.search(q["query"], k=UNITS * 8))
            extra = [t for t in titles(c.search(q["query"], UNITS), UNITS * 2)
                     if t not in seen]
            return (extra + seen)[:UNITS] if extra else seen
        return arm

    rng = random.Random(SEED)
    all_t = sorted({p["title"] for p in pool})
    arms = {"our BM25": lambda q: titles(store.search(q["query"], k=UNITS * 8))}
    shape = {}
    for name, edges, graph in VARIANTS:
        ep, gp = DATA / edges, DATA / graph
        if not ep.exists() or not ep.stat().st_size:
            print(f"  skipped, no edges yet: {name}")
            continue
        g = build(ep, gp)
        rows = [json.loads(l) for l in ep.open()]
        cost = sum(r.get("usage", {}).get("cost", 0) for r in rows)
        if not cost:                       # older logs carry tokens, not cost
            tin = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in rows)
            tout = sum(r.get("usage", {}).get("completion_tokens", 0) for r in rows)
            rate = {"gpt-oss-120b free": (0.04, 0.17),
                    "gpt-oss-120b typed": (0.04, 0.17),
                    "gpt-5.6-luna": (0.10, 0.60),
                    "gpt-5.6-terra": (1.00, 6.00)}
            a, b = next((v for k, v in rate.items() if k in name), (0, 0))
            cost = tin / 1e6 * a + tout / 1e6 * b
        shape[name] = {"articles": len(rows), "edges": len(g),
                       "nodes": len(g._nodes()), "cost": round(cost, 3)}
        arms[name] = walk_arm(g)
    arms["· control: oracle"] = lambda q: list(gold_of(q))[:UNITS]
    arms["· control: noise"] = lambda q: rng.sample(all_t, UNITS)

    out, rows = [], {}
    print(f"\nMultiHop-RAG · {len(qs)} questions · {UNITS} articles per answer\n")
    for name, arm in arms.items():
        per = {}
        for i, q in enumerate(qs):
            got, gold = arm(q), gold_of(q)
            per[i] = recall(got, gold)
            out.append({"arm": name, "q": i, "gold": sorted(gold),
                        "got": list(got), "hit": sorted(set(got) & gold),
                        "recall": per[i]})
        rows[name] = per
        print(f"  {name:<28} done", flush=True)
    (RAW / "a2_extractors_rows.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out))

    base = rows["our BM25"]
    md = ["# Extractor variants — recomputed from the raw rows", "",
          f"MultiHop-RAG · {len(qs)} inference questions · unit is the article "
          f"· {UNITS} per answer. Every arm walks a graph built from the same "
          "609 articles by a different model; the only variable is the "
          "extractor.", "",
          "| arm | articles | edges | nodes | cost | recall | fully | at least one | paired vs BM25 | p |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, per in rows.items():
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        s = shape.get(name, {})
        md.append(
            f"| {name} | {s.get('articles','—')} | {s.get('edges','—')} | "
            f"{s.get('nodes','—')} | "
            f"{('$%.2f' % s['cost']) if s.get('cost') is not None else '—'} | "
            f"{statistics.mean(per.values()):.3f} | "
            f"{sum(v >= 1.0 for v in per.values()) / len(per):.3f} | "
            f"{sum(v > 0 for v in per.values()) / len(per):.3f} | "
            f"{p['only_B']}–{p['only_A']} | {p['p']:.4f} |")
    (RAW / "extractors.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[4:]))
    print(f"\n→ {RAW / 'a2_extractors_rows.jsonl'}\n→ {RAW / 'extractors.md'}")


if __name__ == "__main__":
    main()

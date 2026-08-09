"""
Every arm, every question, one row each — the raw data the tables are made of.

A table is a summary and a summary is not evidence: this project has already
reported 0.878 where the raw held 0.798, and read a graph arm as "adds nothing"
when it was returning 99 % of the corpus. So each arm's per-question result is
written out with what it retrieved and what the gold was, and the tables are
recomputed from these rows rather than printed alongside them.

    python stands/dump_raw.py            # both stands, all arms
    python stands/dump_raw.py --no-gfy   # skip the competitor (it is slow)

Writes `raw/a1_rows.jsonl` and `raw/a2_rows.jsonl`, then `raw/tables.md`
derived from them.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval"))

from bench import paired                                    # noqa: E402
from mhrag import load_corpus, load_queries                 # noqa: E402
from stand_a1 import questions as rfc_questions, RELATIONS  # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge           # noqa: E402

RAW = ROOT / "raw"
DATA = REPO / "eval" / "data"
BIN = Path(os.environ.get("GRAPHIFY_BIN",
           Path.home() / "Documents/Development/aichain/temp/graphify"
                         "/.venv/bin/graphify"))
UNITS = 10
SEED = 20260806


def recall(found, gold) -> float:
    gold = set(gold)
    return len(gold & set(found)) / len(gold) if gold else 0.0


def env() -> dict:
    p = Path(os.environ.get("BYHEART_ENV_FILE",
                        Path.home() / "Documents/Development/aichain/.env"))
    for line in p.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "OPENROUTER_API_KEY":
            k = kv.split("=", 1)[1].strip().strip('"').strip("'")
            return {**os.environ, "OPENAI_API_KEY": k,
                    "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
                    "OPENAI_MODEL": "openai/gpt-oss-120b"}
    raise SystemExit("no OPENROUTER_API_KEY")


def to_graphify(edges, path, id_of, file_of):
    nodes = {}
    for e in edges:
        for side in ("s", "o"):
            n = e[side]
            if n not in nodes:
                nodes[n] = {"label": n, "file_type": "document",
                            "source_file": file_of(n), "source_location": None,
                            "source_url": None, "captured_at": None,
                            "author": None, "contributor": None, "id": id_of(n),
                            "community": 0, "norm_label": n.lower()}
    links = [{"relation": e["p"], "confidence": "EXTRACTED",
              "confidence_score": 1.0, "source_file": file_of(e["s"]),
              "source_location": None, "weight": 1.0,
              "source": id_of(e["s"]), "target": id_of(e["o"])} for e in edges]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(
        {"directed": False, "multigraph": False, "graph": {},
         "nodes": list(nodes.values()), "links": links, "hyperedges": []},
        ensure_ascii=False))
    return len(nodes), len(links)


def run(name, qs, arms, out: Path):
    """One row per (arm, question). Nothing is aggregated here."""
    rows = []
    for arm_name, arm in arms.items():
        slow = arm_name.startswith("graphify")
        with ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(arm, qs)) if slow else [arm(q) for q in qs]
        for i, (q, g) in enumerate(zip(qs, got)):
            gold = q["_gold"]
            rows.append({"stand": name, "arm": arm_name, "q": i,
                         "class": q.get("_class", ""), "gold": sorted(gold),
                         "got": list(g), "hit": sorted(set(g) & gold),
                         "recall": recall(g, gold)})
        print(f"  {arm_name:<30} done", flush=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    print(f"  → {out}  ({len(rows)} rows)")
    return rows


def table(rows, base_arm) -> list:
    by = defaultdict(dict)
    cls = {}
    for r in rows:
        by[r["arm"]][r["q"]] = r["recall"]
        cls[r["q"]] = r["class"]
    base = by[base_arm]
    out = ["| arm | recall | fully | at least one | paired vs base | p |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm, per in by.items():
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        out.append(f"| {arm} | {statistics.mean(per.values()):.3f} | "
                   f"{sum(v >= 1.0 for v in per.values()) / len(per):.3f} | "
                   f"{sum(v > 0 for v in per.values()) / len(per):.3f} | "
                   f"{p['only_B']}–{p['only_A']} | {p['p']:.4f} |")
    return out


def main(with_gfy: bool) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    E = env()
    rng = random.Random(SEED)
    md = ["# Tables recomputed from the raw rows", ""]

    # ── A1 ────────────────────────────────────────────────────────────────
    store, graph = Knowledge(DATA / "rfc.db"), Graph(DATA / "rfc.graph.jsonl")
    doc = lambda s: s.split(" §")[0]
    slug = lambda d: "rfc" + d.split()[-1]
    docs = sorted({doc(d["source"]) for d in store})
    by_slug = {slug(d): d for d in docs}
    qs = rfc_questions()
    for q in qs:
        q["_gold"] = {doc(x) for x in q["evidence"]}
        q["_class"] = q["class"]
    gp = DATA / "graphify_rfc" / "ours-full.json"
    n, l = to_graphify(list(graph), gp, slug, lambda d: slug(d) + ".txt")
    print(f"A1 · {len(qs)} questions · our graph as graphify: {n} nodes, {l} edges")

    def units(rows, n=UNITS):
        out = []
        for r in rows:
            d = doc(r["source"] if isinstance(r, dict) else r)
            if d not in out:
                out.append(d)
            if len(out) >= n:
                break
        return out

    walk = Corpus(store, graph, k=UNITS, hops=1, relations=RELATIONS,
                  communities=False)

    def a1_graph(q):
        seen = units(store.search(q["question"], k=UNITS * 20))
        extra = [d for d in units(walk.search(q["question"], UNITS), UNITS * 2)
                 if d not in seen]
        return (extra + seen)[:UNITS] if extra else seen

    def a1_gfy(q):
        r = subprocess.run([str(BIN), "query", q["question"], "--graph",
                            str(gp), "--budget", "8000"], capture_output=True,
                           text=True, env=E, timeout=300)
        out = []
        for line in r.stdout.splitlines():
            if line.startswith("NODE "):
                lbl = line[5:].split(" [")[0].strip()
                if lbl in by_slug.values() and lbl not in out:
                    out.append(lbl)
            if len(out) >= UNITS:
                break
        return out

    arms = {"our BM25": lambda q: units(store.search(q["question"], k=UNITS * 20)),
            "our graph": a1_graph,
            "control: oracle": lambda q: list(q["_gold"])[:UNITS],
            "control: noise": lambda q: rng.sample(docs, UNITS)}
    if with_gfy:
        arms["graphify on our edges"] = a1_gfy
    md += ["## A1 · RFC · declared edges · unit is the document", ""]
    md += table(run("a1", qs, arms, RAW / "a1_rows.jsonl"), "our BM25") + [""]

    # ── A2 ────────────────────────────────────────────────────────────────
    pool = load_corpus()
    title_of = {f"p{i}": p["title"] for i, p in enumerate(pool)}
    g2 = Graph(DATA / "mhrag.graph.jsonl")
    tmp = Path(tempfile.mkdtemp())
    st2 = Knowledge(tmp / "m.db")
    st2.add([{"text": p["text"], "source": f"p{i}"} for i, p in enumerate(pool)])
    qs2 = [q for q in load_queries()["inference_query"]
           if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
    for q in qs2:
        q["_gold"] = {v["title"] for v in q["evidence_list"] if v.get("title")}
        q["_class"] = "inference"
        q["question"] = q["query"]
    arts_of = defaultdict(set)
    for e in g2:
        t = title_of.get(e["src"])
        if t:
            arts_of[e["s"]].add(t)
            arts_of[e["o"]].add(t)
    ids = {}
    nid = lambda n: ids.setdefault(n, f"n{len(ids)}")
    gp2 = DATA / "graphify_mhrag" / "ours.json"
    n, l = to_graphify(list(g2), gp2, nid, lambda _: "c.txt")
    print(f"\nA2 · {len(qs2)} questions · our graph as graphify: {n} nodes, {l} edges")

    def titles(rows, n=UNITS):
        out = []
        for r in rows:
            t = title_of.get(r["source"] if isinstance(r, dict) else r)
            if t and t not in out:
                out.append(t)
            if len(out) >= n:
                break
        return out

    walk2 = Corpus(st2, g2, k=UNITS, hops=1, communities=False)

    def a2_graph(q):
        seen = titles(st2.search(q["query"], k=UNITS * 8))
        extra = [t for t in titles(walk2.search(q["query"], UNITS), UNITS * 2)
                 if t not in seen]
        return (extra + seen)[:UNITS] if extra else seen

    def a2_gfy(q):
        r = subprocess.run([str(BIN), "query", q["query"], "--graph", str(gp2),
                            "--budget", "8000"], capture_output=True, text=True,
                           env=E, timeout=300)
        out = []
        for line in r.stdout.splitlines():
            if not line.startswith("NODE "):
                continue
            for t in sorted(arts_of.get(line[5:].split(" [")[0].strip(), ())):
                if t not in out:
                    out.append(t)
            if len(out) >= UNITS:
                break
        return out[:UNITS]

    all_t = sorted({p["title"] for p in pool})
    arms2 = {"our BM25": lambda q: titles(st2.search(q["query"], k=UNITS * 8)),
             "our graph": a2_graph,
             "control: oracle": lambda q: list(q["_gold"])[:UNITS],
             "control: noise": lambda q: rng.sample(all_t, UNITS)}
    if with_gfy:
        arms2["graphify on our edges"] = a2_gfy
    md += ["## A2 · MultiHop-RAG · extracted edges · unit is the article", ""]
    md += table(run("a2", qs2, arms2, RAW / "a2_rows.jsonl"), "our BM25")

    (RAW / "tables.md").write_text("\n".join(md) + "\n")
    print(f"\n→ {RAW / 'tables.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gfy", action="store_true")
    main(not ap.parse_args().no_gfy)

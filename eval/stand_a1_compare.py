"""
A1, three engines side by side: graphify · our BM25 · our graph.

RFC is the corpus, and the unit is the **document**, not the section. That is
a concession to what can be compared rather than a preference: graphify
records provenance as the source file and nothing finer on prose, so scoring
at section level would grade it in a unit it cannot express. Every arm is held
to the same unit and the same cap, and the annotated evidence is collapsed the
same way for all of them.

    python eval/stand_a1_compare.py --write     # RFCs as one file each
    python eval/stand_a1_compare.py --build     # graphify, ~$10, resumable
    python eval/stand_a1_compare.py --score     # the table

The extractor is `gpt-oss-120b` for graphify, which is the model our own graph
used on other corpora. Our RFC graph needs no extractor at all — the relations
are declared in document headers — and that asymmetry is the point rather than
a flaw: it is what a corpus with declared structure buys, and it is reported
as a cost column rather than hidden.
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
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                    # noqa: E402
from stand_a1 import questions, recall, RELATIONS           # noqa: E402
from yait_byheart import Corpus, Graph, Knowledge           # noqa: E402

STORE = HERE / "data" / "rfc.db"
GRAPH = HERE / "data" / "rfc.graph.jsonl"
WORK = HERE / "data" / "graphify_rfc"
BIN = Path(os.environ.get("GRAPHIFY_BIN",
           Path.home() / "Documents/Development/aichain/temp/graphify"
                         "/.venv/bin/graphify"))
ENV = Path(os.environ.get("BYHEART_ENV_FILE",
                      Path.home() / "Documents/Development/aichain/.env"))
OUT = HERE / "results" / "a1_three_engines.md"
SRC = re.compile(r"src=(rfc\d+)\.txt")

UNITS = 10
MODEL = "openai/gpt-oss-120b"
SEED = 20260806


def env() -> dict:
    for line in ENV.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "OPENROUTER_API_KEY":
            k = kv.split("=", 1)[1].strip().strip('"').strip("'")
            return {**os.environ, "OPENAI_API_KEY": k,
                    "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
                    "OPENAI_MODEL": MODEL}
    raise SystemExit("no OPENROUTER_API_KEY")


def doc_of(source: str) -> str:
    """`RFC 4507 §front` → `RFC 4507`. One rule, used by every arm."""
    return source.split(" §")[0]


def slug(doc: str) -> str:
    return "rfc" + doc.split()[-1]


def write_corpus() -> None:
    store = Knowledge(STORE)
    texts = defaultdict(list)
    for d in store:
        texts[doc_of(d["source"])].append(d["text"])
    WORK.mkdir(parents=True, exist_ok=True)
    for doc, parts in texts.items():
        stage = WORK / "_per" / slug(doc)
        stage.mkdir(parents=True, exist_ok=True)
        (stage / f"{slug(doc)}.txt").write_text(
            doc + "\n\n" + "\n\n".join(parts), encoding="utf-8")
    print(f"{len(texts)} documents written under {WORK / '_per'}")


def build(workers: int = 8) -> None:
    e, stages = env(), sorted((WORK / "_per").iterdir())

    def one(stage):
        if (stage / "graphify-out" / "graph.json").exists():
            return None
        got = subprocess.run([str(BIN), ".", "--backend", "openai"],
                             capture_output=True, text=True, env=e,
                             cwd=str(stage), timeout=1800)
        for line in (got.stdout + got.stderr).splitlines():
            if "wrote" in line and "graph.json" in line:
                return None
        return f"  ! {stage.name}: {(got.stdout + got.stderr).strip()[-100:]}"

    print(f"{len(stages)} documents, {workers} at a time, {MODEL}", flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, line in enumerate(pool.map(one, stages), 1):
            if line:
                failed += 1
                print(line, flush=True)
            if i % 25 == 0:
                print(f"  {i}/{len(stages)}", flush=True)
    parts = sorted((WORK / "_per").glob("*/graphify-out/graph.json"))
    print(f"\n{len(parts)} built, {failed} failed — merging")
    out = WORK / "graphify-out"
    out.mkdir(parents=True, exist_ok=True)
    got = subprocess.run([str(BIN), "merge-graphs", *[str(p) for p in parts],
                          "--out", str(out / "graph.json")],
                         capture_output=True, text=True, env=e)
    print((got.stdout + got.stderr).strip().splitlines()[-1][:150])


def score() -> None:
    store, graph = Knowledge(STORE), Graph(GRAPH)
    qs = questions()
    docs = sorted({doc_of(d["source"]) for d in store})
    by_slug = {slug(d): d for d in docs}
    gp = WORK / "graphify-out" / "graph.json"
    e = env()

    def to_docs(rows, n=UNITS):
        out = []
        for r in rows:
            d = doc_of(r["source"] if isinstance(r, dict) else r)
            if d not in out:
                out.append(d)
            if len(out) >= n:
                break
        return out

    def bm25(q):
        return to_docs(store.search(q["question"], k=UNITS * 20))

    walk = Corpus(store, graph, k=UNITS, hops=1, relations=RELATIONS,
                  communities=False)

    def ours(q):
        seen = to_docs(store.search(q["question"], k=UNITS * 20), UNITS)
        got = to_docs(walk.search(q["question"], UNITS), UNITS * 2)
        extra = [d for d in got if d not in seen]
        return (extra + seen)[:UNITS] if extra else seen

    def theirs(q):
        if not gp.exists():
            return []
        r = subprocess.run([str(BIN), "query", q["question"], "--graph",
                            str(gp), "--budget", "8000"],
                           capture_output=True, text=True, env=e, timeout=300)
        out = []
        for m in SRC.finditer(r.stdout):
            d = by_slug.get(m.group(1))
            if d and d not in out:
                out.append(d)
            if len(out) >= UNITS:
                break
        return out

    rng = random.Random(SEED)
    arms = {
        "our BM25": bm25,
        "our graph (declared edges)": ours,
        "graphify (extracted)": theirs,
        "· control: oracle": lambda q: list({doc_of(x) for x in q["evidence"]})[:UNITS],
        "· control: noise": lambda q: rng.sample(docs, UNITS),
    }

    rows, base = {}, None
    print(f"A1 · RFC · {len(qs)} questions · {UNITS} documents per answer\n")
    print(f"  {'engine':<28}{'multihop':>10}{'aggregate':>11}{'all':>8}"
          f"{'vs BM25':>10}")
    for name, arm in arms.items():
        per, by = {}, defaultdict(list)
        with ThreadPoolExecutor(max_workers=8) as ex:
            got = list(ex.map(arm, qs)) if name.startswith("graphify") \
                else [arm(q) for q in qs]
        for i, (q, g) in enumerate(zip(qs, got)):
            per[i] = recall(g, {doc_of(x) for x in q["evidence"]})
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

    o, n = rows["· control: oracle"][2], rows["· control: noise"][2]
    print(f"\n  controls: oracle {o:.3f}, noise {n:.3f} — "
          f"{'pass' if o > 0.95 and n < 0.05 else 'FAIL'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# A1 — three engines on RFC", "",
             f"{len(qs)} questions · unit is the document · {UNITS} per answer "
             f"· graphify extracted by `{MODEL}`, our graph from declared "
             f"headers at no model cost.", "",
             "| engine | multihop | aggregate | all | paired vs BM25 | p |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, (m, a, all_, wb, wa, p) in rows.items():
        lines.append(f"| {name} | {m:.3f} | {a:.3f} | {all_:.3f} | "
                     f"{wb}–{wa} | {p:.4f} |")
    lines += ["", f"Controls: oracle {o:.3f}, noise {n:.3f}."]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\n  → {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.write:
        write_corpus()
    if a.build:
        build(a.workers)
    if a.score:
        score()

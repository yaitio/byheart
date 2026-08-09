"""
graphify on the A2 stand — their system, our corpus, our questions, our metric.

This is not "A2 with a third arm". A2 compares byheart against byheart with one
variable; adding a competitor changes the chunking, the traversal, the graph
format and the ranking all at once, so nothing here is attributable to any
single difference. It answers "how do we stand against them", which is a
different question from "does a graph help", and the two must not be quoted as
one table.

    python eval/stand_a2_graphify.py --build     # ~$2.5, resumable
    python eval/stand_a2_graphify.py --score

**Their extractor runs on the same model as ours.** graphify's `openai` backend
honours `OPENAI_BASE_URL`, so it is pointed at OpenRouter and
`openai/gpt-oss-120b` — the model that built our graph. Their published runs
use Kimi K2.6, which on this corpus would cost about $166 against $2.5 here;
more to the point, holding the extractor fixed is the only way the comparison
is about the systems rather than about who paid for a better model. Their own
fairness rule says the same thing.

**One article per file, one build per article.** graphify batches every file in
a directory into a single call, and past a couple of dozen the model cannot
produce output for all of them — measured earlier at 29 sessions yielding 3
edges where one session alone yielded 22. Three articles batch cleanly here
(43 nodes against 15 for one), but the safe rule is one at a time and
`merge-graphs` afterwards.

**Provenance survives as the filename.** `source_location` comes back null on
prose, but `source_file` is set on every node and edge, and the query output
prints `[src=art0.txt …]`. Since the benchmark grades at article level that is
exactly the unit needed — no passage locator required.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import paired                                    # noqa: E402
from mhrag import load_corpus, load_queries                 # noqa: E402
from stand_a1 import recall                                 # noqa: E402

WORK = HERE / "data" / "graphify_mhrag"
BIN = Path(os.environ.get("GRAPHIFY_BIN",
           Path.home() / "Documents/Development/aichain/temp/graphify"
                         "/.venv/bin/graphify"))
ENV = Path(os.environ.get("BYHEART_ENV_FILE",
                      Path.home() / "Documents/Development/aichain/.env"))
OUT = HERE / "results" / "a2_graphify.md"
SRC = re.compile(r"src=(art\d+)\.txt")

UNITS = 10
# Their default is 2 000. Measured on LOCOMO, raising it to 20 000 changed
# nothing because a depth-2 walk does not reach further; the score step checks
# that again here rather than trusting it.
BUDGET = 8000
MODEL = "openai/gpt-oss-120b"


def key(name: str) -> str:
    for line in ENV.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == name:
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"no {name}")


def env() -> dict:
    return {**os.environ,
            "OPENAI_API_KEY": key("OPENROUTER_API_KEY"),
            "OPENAI_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENAI_MODEL": MODEL}


def articles() -> list:
    """One entry per article, in the order `load_corpus` yields them."""
    by: dict = {}
    for p in load_corpus():
        by.setdefault(p["title"], []).append(p["text"])
    return [{"n": i, "title": t, "text": t + "\n\n" + "\n\n".join(ps)}
            for i, (t, ps) in enumerate(by.items())]


def build(workers: int = 12) -> None:
    arts = articles()
    (WORK / "_per").mkdir(parents=True, exist_ok=True)
    (WORK / "titles.json").write_text(
        json.dumps({f"art{a['n']}": a["title"] for a in arts},
                   ensure_ascii=False))
    e = env()

    def one(a):
        stage = WORK / "_per" / f"art{a['n']}"
        if (stage / "graphify-out" / "graph.json").exists():
            return None
        stage.mkdir(parents=True, exist_ok=True)
        (stage / f"art{a['n']}.txt").write_text(a["text"], encoding="utf-8")
        got = subprocess.run([str(BIN), ".", "--backend", "openai"],
                             capture_output=True, text=True, env=e,
                             cwd=str(stage), timeout=900)
        for line in (got.stdout + got.stderr).splitlines():
            if "wrote" in line and "graph.json" in line:
                return None
        return f"  ! art{a['n']}: {(got.stdout + got.stderr).strip()[-120:]}"

    print(f"{len(arts)} articles, {workers} at a time, model {MODEL}",
          flush=True)
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, line in enumerate(pool.map(one, arts), 1):
            if line:
                failed += 1
                print(line, flush=True)
            if i % 50 == 0:
                print(f"  {i}/{len(arts)}", flush=True)
    parts = sorted((WORK / "_per").glob("*/graphify-out/graph.json"))
    print(f"\n{len(parts)} graphs built, {failed} failed — merging")
    out = WORK / "graphify-out"
    out.mkdir(parents=True, exist_ok=True)
    got = subprocess.run([str(BIN), "merge-graphs", *[str(p) for p in parts],
                          "--out", str(out / "graph.json")],
                         capture_output=True, text=True, env=e)
    print((got.stdout + got.stderr).strip().splitlines()[-1][:160])


def score() -> None:
    import random
    titles = json.loads((WORK / "titles.json").read_text())
    graph = WORK / "graphify-out" / "graph.json"
    if not graph.exists():
        raise SystemExit("build first")
    e = env()

    def reached(q, budget=BUDGET):
        """Every article the walk surfaced, before the cap — the shape check.

        Their failure mode is the mirror of ours: three seeds and a fixed
        depth of two can under-reach as badly as an unbounded walk over-reaches,
        and low recall from a walk that only ever returns two articles is a
        property of the ceiling, not of the architecture. Printed, not assumed.
        """
        try:
            got = subprocess.run(
                [str(BIN), "query", q["query"], "--graph", str(graph),
                 "--budget", str(budget)], capture_output=True, text=True,
                env=e, timeout=300)
        except subprocess.TimeoutExpired:
            return None
        out = []
        for m in SRC.finditer(got.stdout):
            t = titles.get(m.group(1))
            if t and t not in out:
                out.append(t)
        return out

    def arm(q):
        got = reached(q)
        return None if got is None else got[:UNITS]

    qs = [q for q in load_queries()["inference_query"]
          if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
    rng = random.Random(20260806)
    pool_titles = sorted(set(titles.values()))

    # Shape, and how much the budget decides, before any score is read.
    probe = qs[:40]
    sizes = {}
    for b in (2000, BUDGET, 20000):
        got = [reached(q, b) for q in probe]
        got = [g for g in got if g is not None]
        sizes[b] = statistics.median(len(g) for g in got) if got else 0
    total = len(set(titles.values()))
    print(f"  walk surfaces {sizes[BUDGET]:.0f} of {total} articles per "
          f"question ({sizes[BUDGET] / total:.1%} of the corpus)")
    print(f"  budget sensitivity: {sizes[2000]:.0f} · {sizes[BUDGET]:.0f} · "
          f"{sizes[20000]:.0f} articles at 2k · {BUDGET // 1000}k · 20k tokens")
    if sizes[20000] > sizes[BUDGET] * 1.2:
        print("  ← the budget is binding: raise it before reading anything")

    per, lost = {}, 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, got in enumerate(ex.map(arm, qs)):
            gold = {v["title"] for v in qs[i]["evidence_list"] if v.get("title")}
            if got is None:
                lost += 1
                continue
            per[i] = recall(got, gold)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(qs)}", flush=True)
    if lost:
        print(f"  ! {lost} questions lost to timeouts — not scored as misses")

    gold_of = lambda q: {v["title"] for v in q["evidence_list"] if v.get("title")}
    noise = {i: recall(rng.sample(pool_titles, UNITS), gold_of(qs[i]))
             for i in per}
    oracle = {i: recall(list(gold_of(qs[i]))[:UNITS], gold_of(qs[i]))
              for i in per}
    full = sum(1 for v in per.values() if v >= 1.0) / len(per)
    print(f"\ngraphify · {len(qs)} questions · {UNITS} articles per answer")
    o, n = statistics.mean(oracle.values()), statistics.mean(noise.values())
    print(f"  recall {statistics.mean(per.values()):.3f}   fully {full:.3f}")
    print(f"  controls: oracle {o:.3f} (want ≈1.0), noise {n:.3f} (want ≈0) — "
          f"{'pass' if o > 0.95 and n < 0.05 else 'FAIL'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        "# A2 stand — graphify\n\n"
        f"MultiHop-RAG · {len(qs)} inference questions · {UNITS} articles per "
        f"answer · extractor `{MODEL}`, the same model byheart's graph used.\n\n"
        f"| arm | recall | fully answered |\n|---|---:|---:|\n"
        f"| graphify | {statistics.mean(per.values()):.3f} | {full:.3f} |\n"
        f"| · control: oracle | {o:.3f} | — |\n"
        f"| · control: noise | {n:.3f} | — |\n\n"
        f"Walk surfaces {sizes[BUDGET]:.0f}/{total} articles per question; "
        f"budget {BUDGET} tokens, and 20k changes it to {sizes[20000]:.0f}.\n\n"
        "Whole-stack comparison: chunking, traversal, graph format and ranking "
        "all differ, so no single difference is attributable. Read beside "
        "`a2_extracted.md`, never merged into it.\n")
    (WORK / "scores.json").write_text(json.dumps(per))
    print(f"  → {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.build:
        build(a.workers)
    if a.score:
        score()

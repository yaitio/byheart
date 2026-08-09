"""
graphify on LOCOMO, in our harness — their system, our questions, our metric.

Their published numbers cannot be checked: the harness that produced them is
not in the repository, and their BM25 baseline does not reproduce (0.362
published against 0.577–0.679 in every reasonable reading here). So the
comparison stops being about their table and becomes the only thing that was
ever the point — how effective each system is on the same tasks.

Everything below is our run. graphify is installed, fed the same conversations,
asked the same questions, and scored by the same recall@10 against LOCOMO's own
evidence annotations. Their numbers are not used at all.

    python eval/graphify_locomo.py --write     # conversations as .txt
    python eval/graphify_locomo.py --build 3,8 # their extractor, costs money
    python eval/graphify_locomo.py --score     # recall@10, free

Turn ids survive the whole round trip, which is what makes this measurable:
each turn is written as its own line prefixed `[D1:3]`, graphify records that
string as a node's `source_location`, and its query output prints it back —
`NODE studying psychology [src=s1.txt loc=[D1:9] …]`. So the mapping from their
answer to the graded unit is exact rather than inferred.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from run_anchor import load, turns_of, SEED                # noqa: E402

LOCOMO = HERE / "data" / "locomo10.json"
WORK = HERE / "data" / "graphify_locomo"
BIN = Path(os.environ.get("GRAPHIFY_BIN",
           Path.home() / "Documents/Development/aichain/temp/graphify"
                         "/.venv/bin/graphify"))
ENV = Path(os.environ.get("BYHEART_ENV_FILE",
                      Path.home() / "Documents/Development/aichain/.env"))
TURN = re.compile(r"\[(D\d+:\d+)\]")


def moonshot_key() -> str:
    for line in ENV.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "MOONSHOT_API_KEY":
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no MOONSHOT_API_KEY")


def write_corpus() -> None:
    """
    One directory per conversation, one file per session, one line per turn.

    A turn per line and its id in the line is the whole trick: it is the unit
    LOCOMO grades, and it is what comes back out of their query output. A
    coarser layout would make recall unmeasurable for their arm and only for
    theirs, which would not be a fair comparison but a rigged one.
    """
    for ci, conv in enumerate(json.loads(LOCOMO.read_text())):
        out = WORK / f"conv{ci}"
        out.mkdir(parents=True, exist_ok=True)
        c = conv["conversation"]
        for name in sorted((k for k in c if k.startswith("session_")
                            and not k.endswith("date_time")),
                           key=lambda k: int(k.split("_")[1])):
            lines = [f'[{t.get("dia_id")}] {t.get("speaker")}: '
                     f'{t.get("text", "")}' for t in c[name]]
            if lines:
                (out / f"{name}.txt").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")
        print(f"  conv{ci}: {len(list(out.glob('*.txt')))} sessions")


def build(which: "list[int]", workers: int = 4) -> None:
    """
    One session per build, then merged.

    graphify batches every file in a directory into a single LLM call — 25
    sessions arrived as "chunk 1/1" — and the model cannot produce output for
    all of them, so most files silently produce no nodes at all. Its own
    warning says so: "the model returned a response but omitted them."
    Measured: one session alone yields 13 nodes and 22 edges; the same
    session inside a directory of 29 yields part of a graph with 3 edges
    total.

    So each session is built on its own and the graphs are merged afterwards
    with graphify's own `merge-graphs`. This is not working around the tool —
    it is the only way to give it an input it can actually finish.
    """
    import os
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    env = {**os.environ, "MOONSHOT_API_KEY": moonshot_key()}

    def one(job):
        ci, sess = job
        stage = WORK / f"conv{ci}" / "_per_session" / sess.stem
        stage.mkdir(parents=True, exist_ok=True)
        if (stage / "graphify-out" / "graph.json").exists():
            return None
        shutil.copy(sess, stage / sess.name)
        got = subprocess.run([str(BIN), ".", "--backend", "kimi"],
                             capture_output=True, text=True, env=env,
                             cwd=str(stage))
        for line in (got.stdout + got.stderr).splitlines():
            if "wrote" in line and "graph.json" in line:
                return f"   conv{ci}/{sess.stem}: {line.split(':')[-1].strip()}"
        return f"   conv{ci}/{sess.stem}: FAILED"

    jobs = [(ci, f) for ci in which
            for f in sorted((WORK / f"conv{ci}").glob("session_*.txt"))]
    print(f"{len(jobs)} sessions, {workers} at a time")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(one, jobs):
            if line:
                print(line, flush=True)

    for ci in which:
        parts = sorted((WORK / f"conv{ci}" / "_per_session").glob(
            "*/graphify-out/graph.json"))
        if not parts:
            continue
        out = WORK / f"conv{ci}" / "graphify-out"
        out.mkdir(parents=True, exist_ok=True)
        got = subprocess.run(
            [str(BIN), "merge-graphs", *[str(p) for p in parts],
             "--out", str(out / "graph.json")],
            capture_output=True, text=True, env=env)
        print(f"conv{ci}: merged {len(parts)} session graphs — "
              f"{(got.stdout + got.stderr).strip().splitlines()[-1][:100]}")


def graph_path(ci: int) -> Path:
    return WORK / f"conv{ci}" / "graphify-out" / "graph.json"


def query(ci: int, question: str, budget: int = 2000) -> "set[str]":
    """Turn ids graphify's traversal surfaced for a question."""
    got = subprocess.run(
        [str(BIN), "query", question, "--graph", str(graph_path(ci)),
         "--budget", str(budget)],
        capture_output=True, text=True)
    return set(TURN.findall(got.stdout))


def score(which: "list[int]", n: int) -> None:
    from bench import paired
    from yait_byheart.memory import BM25, _scores
    from run_anchor import segments
    import random

    convs = json.loads(LOCOMO.read_text())
    questions = [q for q in load() if q["conv"] in set(which)]
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for q in questions:
        buckets[(q["conv"], q["category"])].append(q)
    chosen, keys = [], sorted(buckets)
    while len(chosen) < n:
        added = 0
        for key in keys:
            if buckets[key] and len(chosen) < n:
                chosen.append(buckets[key].pop(rng.randrange(len(buckets[key]))))
                added += 1
        if not added:
            break

    pools = {ci: segments(turns_of(convs[ci])) for ci in which}

    # Both arms return the same number of turns, because recall rises with
    # whatever you return and the two units are not the same size. Ten
    # byheart segments carry a median of 81 turns; graphify's traversal
    # returns 29 and saturates there — raising its budget from 2 000 to
    # 20 000 tokens changes nothing, because a depth-2 walk simply does not
    # reach further. Scoring them as they come would have measured how much
    # text each hands back, and reported it as retrieval quality.
    CAP = 30

    def rag(q):
        pool = pools[q["conv"]]
        index = BM25().fit([p["text"] for p in pool])
        s = _scores(index, q["question"])
        order = sorted(range(len(pool)), key=lambda i: -s[i])
        got: list = []
        for i in order:
            if s[i] <= 0 or len(got) >= CAP:
                break
            for t in sorted(pool[i]["turns"]):
                if len(got) < CAP:
                    got.append(t)
        return set(got)

    print(f"\n{len(chosen)} questions over conversations {which}\n")
    print(f"  {'arm':<22}{'cat 1':>8}{'cat 2':>8}{'cat 3':>8}{'cat 4':>8}"
          f"{'all':>8}{'vs RAG':>10}")
    # Every byheart arm runs here too, under this protocol rather than the
    # one in run_locomo.py. They were measured there with no cap and ten
    # segments — RAG scores 0.785 that way and 0.585 here — so quoting the two
    # side by side would be comparing against a different ruler.
    from run_locomo import graph_of, arm_graph, arm_hybrid, STRONG
    graphs = {ci: graph_of(ci) for ci in which}
    strong = {ci: graph_of(ci, STRONG) for ci in which}

    def capped(fn, source):
        def arm(q):
            got: list = []
            for p in fn(pools[q["conv"]], source[q["conv"]], q["question"]):
                for t in sorted(p["turns"]):
                    if len(got) < CAP:
                        got.append(t)
            return set(got)
        return arm

    arms = {"RAG (byheart)": rag,
            "byheart GRAPH (oss-120b)": capped(arm_graph, graphs),
            "byheart GRAPH (kimi-k2.6)": capped(arm_graph, strong),
            "byheart hybrid": capped(arm_hybrid, graphs),
            "graphify": lambda q: set(sorted(
                query(q["conv"], q["question"], budget=8000))[:CAP])}
    base = None
    for name, arm in arms.items():
        per = {}
        for i, q in enumerate(chosen):
            ev = set(q["evidence"])
            per[i] = len(ev & arm(q)) / len(ev)
        if base is None:
            base = per
        by = defaultdict(list)
        for i, q in enumerate(chosen):
            by[q["category"]].append(per[i])
        p = paired({i: base[i] >= 1.0 for i in base},
                   {i: per[i] >= 1.0 for i in per}, quiet=True)
        cols = "".join(f"{statistics.mean(by[c]) if by[c] else 0:>8.3f}"
                       for c in "1234")
        print(f"  {name:<22}{cols}{statistics.mean(per.values()):>8.3f}"
              f"{p['only_B']:>5}–{p['only_A']:<4}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--build", default="")
    ap.add_argument("--score", default="")
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.write:
        write_corpus()
    if args.build:
        build([int(c) for c in args.build.split(",")], args.workers)
    if args.score:
        score([int(c) for c in args.score.split(",")], args.n)


if __name__ == "__main__":
    main()

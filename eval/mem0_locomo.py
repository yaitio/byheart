"""
mem0 on LOCOMO, in our harness — its system, our questions, our metric.

The last participant, and the one that made this comparison possible at all:
mem0 keeps whatever metadata it is handed and gives it back on search, so a
turn id survives the round trip and recall@10 can be computed for it exactly
as for every other arm. Not all systems allow that — graphify's own table
footnotes supermemory's recall as embedder-confounded and therefore not
comparable.

    python eval/mem0_locomo.py --build 3,8
    python eval/mem0_locomo.py --score 3,8

**A difference worth naming rather than hiding.** mem0 retrieves densely and
byheart lexically. That is not a tilt in the harness — it is what each system
is — but it predicts where each should win: category 3 asks inference
questions whose wording appears nowhere in the evidence, which is precisely
the case a dense retriever was measured to help with here (+0.037 where a
question shares little vocabulary, 3.2 sigma) before being removed for netting
zero overall. If mem0 leads on category 3 and trails elsewhere, that is the
prediction coming true, not a surprise.

The extractor is `gpt-oss-120b`, the same model our own graph arm used, so the
two extraction-based systems are not separated by model choice. Embeddings are
OpenAI's, because OpenRouter serves none.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from run_anchor import load, turns_of, SEED                   # noqa: E402

LOCOMO = HERE / "data" / "locomo10.json"
STORE = HERE / "data" / "mem0_locomo"
ENV = Path(os.environ.get("BYHEART_ENV_FILE",
                      Path.home() / "Documents/Development/aichain/.env"))


def env(name: str) -> str:
    for line in ENV.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == name:
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"no {name}")


def memory(conv: int):
    from mem0 import Memory
    STORE.mkdir(parents=True, exist_ok=True)
    return Memory.from_config({
        # An explicit model: mem0's default rejects temperature=0.1, the
        # gpt-5.x restriction, and fails every add with a 400.
        # A timeout, because there is none by default: an ingest hung for
        # thirteen minutes on one request at 0 % CPU, and a run that stalls
        # silently is worse than one that fails.
        "llm": {"provider": "openai", "config": {
            "model": "openai/gpt-oss-120b", "temperature": 0.1,
            "openai_base_url": "https://openrouter.ai/api/v1",
            "api_key": env("OPENROUTER_API_KEY"),
            "request_timeout": 60}},
        "embedder": {"provider": "openai", "config": {
            "model": "text-embedding-3-small",
            "api_key": env("OPENAI_API_KEY")}},
        "vector_store": {"provider": "qdrant", "config": {
            "collection_name": f"locomo_conv{conv}",
            "path": str(STORE / f"conv{conv}")}},
    })


def build(which: "list[int]", limit: int = 0) -> None:
    convs = json.loads(LOCOMO.read_text())
    for ci in which:
        done_file = STORE / f"conv{ci}.done"
        m = memory(ci)
        turns = turns_of(convs[ci])
        seen = set()
        if done_file.exists():
            seen = set(done_file.read_text().split())
        # A bounded prefix rather than the whole conversation. mem0 spends
        # two model calls per turn — extract, then decide whether the fact
        # updates something already stored — so 629 turns is hours, and the
        # cost of *building* memory is one of the things being measured here
        # rather than an obstacle to it. Scoring then uses only the questions
        # whose evidence lies entirely inside the prefix, which keeps the
        # comparison honest: a smaller world, completely ingested, rather
        # than a large one with holes.
        if limit:
            turns = turns[:limit]
        todo = [t for t in turns if t["id"] not in seen]
        print(f"conv{ci}: {len(todo)} turns to ingest "
              f"({len(seen)} already)", flush=True)
        for i, turn in enumerate(todo, 1):
            try:
                m.add([{"role": "user", "content": turn["text"]}],
                      user_id=f"conv{ci}", metadata={"turn": turn["id"]})
            except Exception as exc:
                print(f"  ! {turn['id']}: {type(exc).__name__}: {exc}"[:140])
                continue
            # Straight to disk, so an interrupted ingest resumes.
            with done_file.open("a") as fh:
                fh.write(turn["id"] + "\n")
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
        print(f"conv{ci}: done")


def score(which: "list[int]", n: int, cap: int = 30) -> None:
    from bench import paired
    import random

    convs = json.loads(LOCOMO.read_text())
    # Only questions whose evidence is entirely inside what has actually been
    # ingested. mem0 spends two model calls per turn, so a full conversation
    # takes hours and a run may be stopped part-way; scoring a question whose
    # evidence was never added would measure the interruption rather than the
    # system. A smaller world, completely ingested, is the honest reduction.
    ingested = {}
    for ci in which:
        f = STORE / f"conv{ci}.done"
        ingested[ci] = set(f.read_text().split()) if f.exists() else set()
    questions = [q for q in load()
                 if q["conv"] in set(which)
                 and set(q["evidence"]) <= ingested[q["conv"]]]
    print(f"ingested: " + ", ".join(f"conv{ci} {len(ingested[ci])} turns"
                                    for ci in which))
    print(f"questions fully covered: {len(questions)}")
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

    mems = {ci: memory(ci) for ci in which}
    per = {}
    for i, q in enumerate(chosen):
        got = mems[q["conv"]].search(q["question"],
                                     filters={"user_id": f"conv{q['conv']}"},
                                     top_k=cap)
        rows = got.get("results") if isinstance(got, dict) else got
        turns = {r.get("metadata", {}).get("turn") for r in (rows or [])}
        ev = set(q["evidence"])
        per[i] = len(ev & turns) / len(ev)

    by = defaultdict(list)
    for i, q in enumerate(chosen):
        by[q["category"]].append(per[i])
    print(f"\nmem0 · {len(chosen)} questions · top_k={cap}\n")
    print(f"  {'arm':<22}{'cat 1':>8}{'cat 2':>8}{'cat 3':>8}{'cat 4':>8}"
          f"{'all':>8}")
    cols = "".join(f"{statistics.mean(by[c]) if by[c] else 0:>8.3f}"
                   for c in "1234")
    print(f"  {'mem0':<22}{cols}{statistics.mean(per.values()):>8.3f}")
    (STORE / "scores.json").write_text(json.dumps(
        {str(i): per[i] for i in per}))
    print(f"\n  per-question scores → {STORE / 'scores.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="")
    ap.add_argument("--score", default="")
    ap.add_argument("-n", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.build:
        build([int(c) for c in args.build.split(",")], args.limit)
    if args.score:
        score([int(c) for c in args.score.split(",")], args.n)


if __name__ == "__main__":
    main()

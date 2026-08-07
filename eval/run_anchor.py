"""
The anchor: can a published baseline be reproduced before anything is compared?

graphify publishes LOCOMO numbers — BM25 at 31.3 % QA accuracy and 0.362
recall@10 — but not the harness that produced them. 285 Python files in the
repository, not one mentions LOCOMO; the adapters, the judge and the runner are
absent. So "run inside their harness" is not available, and the only honest
route is to rebuild it from the published description and check the rebuild
against their own baseline first.

**This file tests the half that needs no model.** recall@10 is pure retrieval
against LOCOMO's own evidence annotations: no judge, no key facts, no reader,
nothing to argue about, and it costs nothing to run. If BM25 here reproduces
0.362, the retrieval half of their harness is rebuilt. If it does not, nothing
downstream counts and no money should be spent.

    python eval/run_anchor.py

Three degrees of freedom their description leaves open, fixed here and stated
rather than hidden — each one moves the number:

* **which 300.** LOCOMO holds 1 986 questions; they used 300 and did not say
  which. Taken here as a stratified sample over the ten conversations and the
  scored categories, seed fixed.
* **which categories.** Mem0's published protocol scores 1–4 and excludes 5
  (adversarial, answerable from nothing). Followed here, because it is the
  standard both Mem0 and byheart already report on.
* **the retrieval unit.** Their baselines share a "harness-built index" of
  unstated granularity. Fixed-size passages cut on turn boundaries are used
  for the anchor, and byheart's topic segments are reported beside it — the
  difference between them is one of the things this study is about.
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

from yait_byheart.memory import BM25, _scores          # noqa: E402

LOCOMO = HERE / "data" / "locomo10.json"
SEED = 20260807
N = 300
SCORED = {"1", "2", "3", "4"}          # Mem0's protocol: 5 is adversarial
CHUNK = 900                            # characters, cut on turn boundaries
K = 10


def load() -> list:
    """Every scored question, with its conversation and evidence turns."""
    out = []
    for ci, conv in enumerate(json.loads(LOCOMO.read_text())):
        for qa in conv.get("qa") or []:
            if str(qa.get("category")) not in SCORED:
                continue
            evidence = qa.get("evidence") or []
            if isinstance(evidence, str):
                evidence = [e.strip(" '\"") for e in
                            evidence.strip("[]").split(",") if e.strip()]
            if not evidence:
                continue
            out.append({"conv": ci, "question": qa["question"],
                        "answer": qa.get("answer"),
                        "category": str(qa.get("category")),
                        "evidence": [str(e) for e in evidence]})
    return out


def turns_of(conv: dict) -> list:
    """Every turn of a conversation, in order, with its session date."""
    out = []
    for key in sorted((k for k in conv["conversation"]
                       if k.startswith("session_") and not k.endswith("date_time")),
                      key=lambda k: int(k.split("_")[1])):
        when = conv["conversation"].get(f"{key}_date_time", "")
        for turn in conv["conversation"][key]:
            out.append({"id": turn.get("dia_id"), "when": when,
                        "text": f'{turn.get("speaker")}: {turn.get("text", "")}'})
    return out


def passages(turns: list, size: int) -> list:
    """
    Fixed-size passages, cut on turn boundaries.

    A turn is never split: half a line of dialogue retrieves nothing and
    cannot hold an answer, and the evidence annotations are per turn, so a
    passage that straddles one would make recall ambiguous.
    """
    out, cur, ids, n = [], [], [], 0
    for turn in turns:
        if n and n + len(turn["text"]) > size:
            out.append({"text": "\n".join(cur), "turns": set(ids)})
            cur, ids, n = [], [], 0
        cur.append(turn["text"])
        ids.append(turn["id"])
        n += len(turn["text"])
    if cur:
        out.append({"text": "\n".join(cur), "turns": set(ids)})
    return out


def segments(turns: list) -> list:
    """byheart's unit: the same cut, but only ever on a speaker change."""
    out, cur, ids, n = [], [], [], 0
    for i, turn in enumerate(turns):
        starts_pair = i == 0 or turns[i - 1]["text"].split(":")[0] != \
            turn["text"].split(":")[0]
        if n >= CHUNK and starts_pair:
            out.append({"text": "\n".join(cur), "turns": set(ids)})
            cur, ids, n = [], [], 0
        cur.append(turn["text"])
        ids.append(turn["id"])
        n += len(turn["text"])
    if cur:
        out.append({"text": "\n".join(cur), "turns": set(ids)})
    return out


def recall_at_k(pool: list, question: str, evidence: list, k: int) -> float:
    """Share of the evidence turns whose passage came back in the top k."""
    index = BM25().fit([p["text"] for p in pool])
    scores = _scores(index, question)
    order = sorted(range(len(pool)), key=lambda i: -scores[i])[:k]
    got: set = set()
    for i in order:
        got |= pool[i]["turns"]
    return len(set(evidence) & got) / len(evidence)


def main() -> None:
    convs = json.loads(LOCOMO.read_text())
    questions = load()
    rng = random.Random(SEED)

    # Stratified over conversation and category, so the sample cannot be
    # dominated by whichever conversation happens to be longest.
    buckets = defaultdict(list)
    for q in questions:
        buckets[(q["conv"], q["category"])].append(q)
    chosen: list = []
    keys = sorted(buckets)
    while len(chosen) < N:
        added = 0
        for key in keys:
            if buckets[key] and len(chosen) < N:
                chosen.append(buckets[key].pop(rng.randrange(len(buckets[key]))))
                added += 1
        if not added:
            break

    print(f"LOCOMO · {len(questions)} scored questions (categories "
          f"{'+'.join(sorted(SCORED))}) · sampled {len(chosen)}, seed {SEED}\n")

    pools = {}
    for ci, conv in enumerate(convs):
        turns = turns_of(conv)
        pools[ci] = {"fixed": passages(turns, CHUNK),
                     "segments": segments(turns)}

    print(f"  {'unit':<22}{'passages':>10}{'recall@10':>12}{'by category':>28}")
    for unit in ("fixed", "segments"):
        got, by_cat = [], defaultdict(list)
        for q in chosen:
            r = recall_at_k(pools[q["conv"]][unit], q["question"],
                            q["evidence"], K)
            got.append(r)
            by_cat[q["category"]].append(r)
        cats = "  ".join(f"{c}:{statistics.mean(v):.2f}"
                         for c, v in sorted(by_cat.items()))
        total = sum(len(pools[ci][unit]) for ci in pools)
        print(f"  {unit:<22}{total:>10}{statistics.mean(got):>12.3f}"
              f"{cats:>28}")

    print(f"\n  graphify's published BM25 baseline: recall@10 = 0.362")
    print("  If the fixed-passage row lands near it, the retrieval half of "
          "their\n  harness is rebuilt and the rest of the study can be paid "
          "for. If not,\n  nothing measured against their numbers counts.")


if __name__ == "__main__":
    main()

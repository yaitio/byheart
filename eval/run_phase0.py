"""
Phase 0: does the instrument read, and does the baseline leave room?

Two questions, in this order, and neither is about the graph.

**Does the metric work?** An oracle arm is handed the gold passages and must
score ≈1.0; a noise arm is handed random ones and must score ≈0. If the oracle
comes in low, what is broken is the measurement, and every comparison built on
it is biased in a direction nothing downstream will show.

**Can the baseline fail?** Plain retrieval has to fall short somewhere, or no
graph can demonstrate anything. If it already answers the multihop class, the
questions are too easy and get rewritten — not the conclusion.

    python eval/run_phase0.py            # dev split
    python eval/run_phase0.py --holdout  # once, at the end

Evidence recall is the metric, not answer correctness. Correctness mixes the
retrieval layer with whatever model writes the answer; recall is what this
layer controls, and it needs no model at all — so the whole of phase 0 costs
nothing to run and can be repeated after every change.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from bench import controls, paired                       # noqa: E402
from yait_byheart.knowledge import Knowledge             # noqa: E402

STORE = HERE / "data" / "rfc.db"
QUESTIONS = HERE / "data" / "rfc_questions.json"


def recall(found: "list[str]", gold: "list[str]") -> float:
    """Share of the gold passages that came back. Nothing else counts."""
    if not gold:
        return 0.0
    return len(set(found) & set(gold)) / len(gold)


# ── the arms ─────────────────────────────────────────────────────────────────

def baseline(store: Knowledge, k: int):
    def arm(q):
        return [h["source"] for h in store.search(q["question"], k=k)]
    return arm


def graph_arm(corpus, k: int):
    """The same store, read with its structure. No model is called here."""
    def arm(q):
        return [h["source"] for h in corpus.search(q["question"], k=k)]
    return arm


def oracle_arm(k: int):
    """Hands back the answer. Anything below 1.0 indicts the metric."""
    def arm(q):
        return list(q["evidence"])[:k]
    return arm


def noise_arm(store: Knowledge, k: int, seed: int = 3):
    """Hands back unrelated passages. Anything above 0 indicts it too."""
    rng = random.Random(seed)
    pool = [d["source"] for d in store]
    def arm(q):
        return rng.sample(pool, k)
    return arm


# ── running ──────────────────────────────────────────────────────────────────

def score(arm, questions: list) -> "dict[str, float]":
    return {q["id"]: recall(arm(q), q["evidence"]) for q in questions}


def by_class(scores: dict, questions: list) -> "dict[str, list]":
    index = {q["id"]: q for q in questions}
    out = defaultdict(list)
    for qid, value in scores.items():
        out[index[qid]["class"]].append(value)
    return dict(out)


def table(title: str, scores: dict, questions: list) -> None:
    index = {q["id"]: q for q in questions}
    print(f"\n{title}")
    print(f"  {'class':<12}{'origin':<8}{'recall':>9}{'solved':>9}{'n':>5}")
    groups = defaultdict(list)
    for qid, value in scores.items():
        q = index[qid]
        groups[(q["class"], q["origin"])].append(value)
    for (cls, origin), values in sorted(groups.items()):
        solved = sum(1 for v in values if v >= 1.0) / len(values)
        print(f"  {cls:<12}{origin:<8}{statistics.mean(values):>9.3f}"
              f"{solved:>9.1%}{len(values):>5}")
    allv = list(scores.values())
    print(f"  {'ALL':<20}{statistics.mean(allv):>9.3f}"
          f"{sum(1 for v in allv if v >= 1.0)/len(allv):>9.1%}{len(allv):>5}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--hops", type=int, default=1)
    ap.add_argument("--no-communities", action="store_true",
                    help="walk only; skip widening into the subject area")
    ap.add_argument("--all-edges", action="store_true",
                    help="follow citations too, not only asserted relations")
    args = ap.parse_args()

    data = json.loads(QUESTIONS.read_text())
    split = "holdout" if args.holdout else "dev"
    questions = data[split]
    print(f"set {data['hash']}  ·  {split} split  ·  {len(questions)} questions"
          f"  ·  top-{args.k}")
    if args.holdout:
        print("  (the held-back split — opening it is a one-time act)")

    store = Knowledge(STORE)
    print(f"  corpus: {len(store):,} passages")

    # 1. the instrument, before anything measured with it
    ok = controls(list(score(oracle_arm(args.k), questions).values()),
                  list(score(noise_arm(store, args.k), questions).values()))
    if not ok:
        print("\nstopping: nothing measured with a broken metric is worth "
              "reading.")
        raise SystemExit(1)

    # 2. the baseline
    base = score(baseline(store, args.k), questions)
    table("baseline — plain lexical retrieval", base, questions)

    # 3. the same corpus read with its structure
    graph_path = HERE / "data" / "rfc.graph.jsonl"
    withg = None
    if graph_path.exists():
        from yait_byheart import Corpus, Graph
        # Only relations the series asserts about itself. Following citations
        # as well doubled the document scope (4.2 → 20.9) and halved what was
        # solved (6 → 3 of 20): a "see also" is not a claim, and treating it as
        # one answers "what replaced this" with whatever happened to be cited.
        rels = None if args.all_edges else ("obsoletes", "updates")
        corpus = Corpus(store, Graph(graph_path), hops=args.hops, relations=rels,
                        communities=not args.no_communities)
        withg = score(graph_arm(corpus, args.k), questions)
        table(f"with the graph — {len(corpus.graph)} edges, {args.hops} hop(s), "
              f"{'all relations' if args.all_edges else 'asserted relations only'}, "
              f"no model call", withg, questions)

    # 4. the gate
    per_class = by_class(base, questions)
    print("\ngate")
    for name in ("multihop", "aggregate"):
        value = statistics.mean(per_class.get(name, [0]))
        verdict = ("room to show something" if value < 0.8 else
                   "TOO EASY — rewrite the questions, not the conclusion")
        print(f"  {name:<12}{value:>7.3f}   {verdict}")

    # 5. does the structure earn itself?
    if withg:
        print("\nbaseline → with the graph, by class")
        gclass = by_class(withg, questions)
        for name in sorted(per_class):
            was = statistics.mean(per_class[name])
            now = statistics.mean(gclass.get(name, [0]))
            arrow = "→" if abs(now - was) < 1e-9 else ("↑" if now > was else "↓")
            print(f"  {name:<12}{was:>7.3f} {arrow} {now:<7.3f}"
                  f"  {now - was:+.3f}")
        paired({q: base[q] >= 1.0 for q in base},
               {q: withg[q] >= 1.0 for q in withg},
               names=("base", "graph"))


if __name__ == "__main__":
    main()

"""
Does the simple shape need its two extra parts?

The shape proposed is: the last N turns, plus BM25 top-K segments, arranged by
date. Only the middle part has been measured. Recency and ordering were
asserted — recency "for anaphora", ordering "because sequence is information" —
and neither claim has ever been tested here.

Evidence recall cannot settle either: it is a set-membership test, and both
recency and ordering change what a *reader* receives, not which units were
selected. So this measures answer correctness instead, on LoCoMo's short
factual answers, by normalized containment — no judge model, and therefore no
judge's leniency to argue about.

Four arrangements over identical units and an identical budget:

    ranked        top-K segments in rank order, nothing else
    ranked+last   the same, plus the final turns of the conversation
    dated         top-K segments sorted by date
    dated+last    both
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import BM25, bank_segment, load

from adapters import aichain

BUDGET = int(os.environ.get("BUDGET", 6000))
N_LAST = 6
answer_model = aichain("claude-haiku-4-5", temperature=0.0)


def norm(s):
    return re.sub(r"[\s.,;:!?'\"()-]+", "", str(s).lower())


def hit(ans, gold):
    g = norm(gold)
    return bool(g) and g in norm(ans)


def build(bank, ranker, question, turns, *, dated, with_last):
    order = ranker.rank(question)
    picked, used = [], 0
    if with_last:
        tail = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[-N_LAST:])
        used += len(tail)
    for i in order:
        t = bank[i]["text"]
        if used + len(t) > BUDGET:
            break
        picked.append(bank[i]); used += len(t)
    if dated:
        picked.sort(key=lambda u: u["lo"])
    parts = [u["text"] for u in picked]
    if with_last:
        parts.append("The latest turns of the conversation:\n" + tail)
    return "\n\n".join(parts)


def ask(context, question):
    msgs = [{"role": "user", "parts": [{"type": "text",
             "text": f"Fragments of a conversation:\n\n{context}"}]},
            {"role": "user", "parts": [{"type": "text",
             "text": f"{question}\nAnswer briefly, the fact only."}]}]
    try:
        return str(answer_model(msgs))
    except Exception as exc:
        return f"(error: {type(exc).__name__})"


def main():
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load(10)
    rnd = random.Random(11)
    probes = []
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        short = [q for q in c["qa"]
                 if isinstance(q.get("answer"), str) and 0 < len(q["answer"]) < 40]
        for q in rnd.sample(short, min(25, len(short))):
            probes.append((ci, q))
    print(f"probes: {len(probes)} from {len(cache)} conversations, budget {BUDGET}")

    banks, rankers = {}, {}
    for ci in sorted(int(k) for k in cache):
        b = bank_segment(convs[ci]["turns"], cache[str(ci)])
        banks[ci] = b
        rankers[ci] = BM25([u["text"] for u in b])

    # floor: can the model answer with no context at all?
    void = 0
    kept = []
    for ci, q in probes:
        if hit(ask("(no context)", q["question"]), q["answer"]):
            void += 1
        else:
            kept.append((ci, q))
    print(f"floor check: {void} probes dropped as guessable, {len(kept)} kept\n")

    modes = {"ranked": (False, False), "ranked+last": (False, True),
             "dated": (True, False), "dated+last": (True, True)}
    score = {m: 0 for m in modes}
    for ci, q in kept:
        for m, (dated, last) in modes.items():
            ctx = build(banks[ci], rankers[ci], q["question"],
                        convs[ci]["turns"], dated=dated, with_last=last)
            if hit(ask(ctx, q["question"]), q["answer"]):
                score[m] += 1
    n = len(kept)
    print(f"{'shape':<13} {'right':>8} {'share':>7}")
    for m in modes:
        print(f"{m:<13} {score[m]:>4}/{n:<4} {score[m]/n:>6.1%}")


if __name__ == "__main__":
    main()

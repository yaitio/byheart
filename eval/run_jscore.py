"""
J-score on LoCoMo, by Mem0's own published methodology.

Everything measured here so far has been retrieval recall, which is upstream of
the number the field actually quotes. This closes that gap using the evaluation
Mem0 open-sourced (`mem0ai/memory-benchmarks`) rather than one invented here,
because a judged score is only comparable when the judge and its rubric match:
a previous attempt with substring matching produced 26 % on answers whose
evidence recall was 0.84, and every "wrong" answer inspected turned out right.

Their methodology, followed as published:

* categories 1–4 are scored, category 5 (adversarial) is excluded;
* a binary judge returns CORRECT or WRONG;
* the rubric is deliberately generous — one correct item out of a gold list is
  enough, paraphrases count, extra detail is never penalised, dates within
  14 days match. Their 92.5 is measured on this scale, so ours must be too.

Their answer-generation prompt is long and prescriptive, and it contributes to
their score as much as the memory does. Two conditions are therefore run: the
same retrieval read by their prompt, and by a plain one. The gap between those
two is how much of a published number belongs to prompt engineering.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo

from adapters import aichain
from yait_byheart.memory import Memory

CATEGORY_NAMES = {1: "multi-hop", 2: "temporal", 3: "open-domain",
                  4: "single-hop", 5: "adversarial"}
SCORED = (1, 2, 3, 4)          # 5 excluded, as they exclude it

JUDGE = """Label the generated answer as CORRECT or WRONG.

## Rules
1. PARTIAL CREDIT: if the generated answer includes AT LEAST ONE correct item
   from the gold answer's list, mark CORRECT. Only mark WRONG if NONE appear.
2. PARAPHRASES COUNT: the same concept in different words is CORRECT. Judge
   semantic meaning, not exact wording.
3. EXTRA DETAIL IS FINE: a longer answer containing the gold facts plus more is
   CORRECT. Never penalise detail.
4. DATE TOLERANCE: dates within 14 days match. Durations within 50 % match.
5. SEMANTIC OVERLAP: same topic and core idea is CORRECT. For emotions, the
   same valence is CORRECT.
6. SAME REFERENT: naming the same entity is CORRECT even with different
   description.
7. FOCUS ON KNOWLEDGE, NOT WORDING.

## ONLY mark WRONG if
- the generated answer contains ZERO correct items from the gold answer
- the answer addresses a completely different topic

## Question
Question: {question}
Gold answer: {answer}
Generated answer: {response}

Return JSON with "reasoning" (one sentence) and "label" (CORRECT or WRONG)."""

THEIR_PROMPT = """You are answering a question using retrieved memories from past conversations.

## Step 1: SCAN ALL MEMORIES
Read EVERY memory below. Note each one relevant to the question. Do NOT stop at
the first — details are scattered, and a memory near the end is as likely to
hold the answer as one near the beginning.

## Step 2: ENTITY VERIFICATION
Confirm each memory is about the correct person. In two-person conversations
both speakers' actions are relevant, but check the attribution.

## Step 3: COMBINE AND CROSS-REFERENCE
Combine facts across memories about the same topic. For counting questions,
enumerate each instance explicitly with its date before giving a count.
Decompose complex sentences — each clause may be the answer.

## Step 4: SELECT THE BEST ANSWER
Do not assume the highest-ranked memory is correct. Always choose the MOST
SPECIFIC detail: a name, title or number beats a generic description. Report
what was actually DONE, not what was merely offered.

## Step 5: TEMPORAL GROUNDING
These conversations took place around {reference_date}; all events are in
2022–2024. Calculate time relative to that date, never to today. Use dates
stated in the text; do not invent them.

## Memories
{context}

## Question
{question}

Answer in English, as briefly as the question allows."""

PLAIN_PROMPT = """Fragments of past conversations:

{context}

Question: {question}
Answer in English, briefly, using only the fragments."""


def extract_label(text: str) -> bool:
    t = str(text)
    m = re.search(r'"label"\s*:\s*"?(CORRECT|WRONG)', t, re.I)
    if m:
        return m.group(1).upper() == "CORRECT"
    return bool(re.search(r"\bCORRECT\b", t, re.I)) and not re.search(r"\bWRONG\b", t, re.I)


def main():
    model = aichain(os.environ.get("MODEL", "claude-haiku-4-5"), temperature=0.0)
    judge = aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"), temperature=0.0)
    budget = int(os.environ.get("BUDGET", 10000))
    per_conv = int(os.environ.get("PER_CONV", 20))

    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    rng = __import__("random").Random(7)

    probes = []
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        pool = [q for q in c["qa"] if q.get("category") in SCORED]
        for q in rng.sample(pool, min(per_conv, len(pool))):
            probes.append((ci, q))
    print(f"J-score by Mem0's methodology: {len(probes)} questions, categories 1-4, "
          f"budget {budget}")

    mems = {}
    for ci in sorted(int(k) for k in cache):
        turns = convs[ci]["turns"]
        m = Memory(budget=budget, stability=0)
        for t in turns:
            role = "user" if t["speaker"] == turns[0]["speaker"] else "assistant"
            m.append(role, t["text"], when=t.get("date", ""))
        m.bounds = sorted({0} | set(cache[str(ci)]))
        mems[ci] = m

    results = {"their prompt": {}, "plain prompt": {}}
    for ci, q in probes:
        ctx_msgs = mems[ci].compose(q["question"])["messages"]
        ctx = "\n\n".join(p["text"] for m in ctx_msgs[:-1] for p in m["parts"])
        date = convs[ci]["turns"][0].get("date", "2023")
        for name, tpl in (("their prompt", THEIR_PROMPT), ("plain prompt", PLAIN_PROMPT)):
            prompt = (tpl.format(context=ctx, question=q["question"],
                                 reference_date=date)
                      if "{reference_date}" in tpl
                      else tpl.format(context=ctx, question=q["question"]))
            try:
                ans = str(model([{"role": "user",
                                  "parts": [{"type": "text", "text": prompt}]}]))
                verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                          "text": JUDGE.format(question=q["question"],
                                               answer=q["answer"], response=ans)}]}]))
                ok = extract_label(verdict)
            except Exception:
                ok = False
            cat = CATEGORY_NAMES[q["category"]]
            results[name].setdefault(cat, []).append(ok)

    print(f"\n{'category':<14} " + " ".join(f"{k:>16}" for k in results))
    cats = sorted({c for r in results.values() for c in r})
    for cat in cats:
        row = []
        for name in results:
            v = results[name].get(cat, [])
            row.append(f"{sum(v)/len(v)*100:>5.1f}% (n={len(v)})" if v else "—")
        print(f"{cat:<14} " + " ".join(f"{c:>16}" for c in row))
    print(f"{'TOTAL':<14} " + " ".join(
        f"{statistics.mean([x for v in r.values() for x in v])*100:>10.1f}%     "
        for r in results.values()))
    print(f"\nMem0's published LoCoMo claim: 92.5 (J-score, same scale)")


if __name__ == "__main__":
    main()

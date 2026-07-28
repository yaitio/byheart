"""
Is the ten-point loss the memory or the prompt?

Asked inside a conversation, MultiHop questions scored 53.5 % against 63.6 %
with the corpus alone. That was read as the cost of holding two sources at
once. One answer suggests otherwise:

    question  which company removed AI songs and launched an AI DJ
    gold      Spotify
    ceiling   "**Spotify** is the company discussed in both sources…"   correct
    in-convo  "## Step 1: SCAN ALL MEMORIES … They contain conversations
             between Caroline and Melanie about personal topics…"      no answer

The model did not fail to find the article. It followed the prompt, and the
prompt is Mem0's, written for a memory of conversations and nothing else: scan
all *memories*, verify attribution because *in two-person conversations both
speakers' actions are relevant*. Against a news article those instructions do
not help, they steer.

So the same questions, the same contexts, one prompt swapped for a neutral one
that carries the same useful instructions — read everything, combine across
fragments, prefer the specific, ground time on this date — and says nothing
about what kind of material it is looking at. Paired, because the question is a
difference and the questions vary far more than the prompts do.

Both sides are run: if the neutral prompt only helps external questions and
hurts the conversation ones, it is a trade and not a fix. The Mem0 comparison
keeps their prompt regardless — a published number is only comparable while the
thing around it is unchanged.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench
from locomo_units import load as load_locomo
from mhrag import Source, load_corpus, load_queries
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, extract_label
from run_steps import stratified

from adapters import aichain
from yait_byheart.memory import Memory

BUDGET = int(os.environ.get("BUDGET", 10000))
WORKERS = int(os.environ.get("WORKERS", 6))
N_LOCO = int(os.environ.get("N_LOCO", 77))
N_MH = int(os.environ.get("N_MH", 99))
TRACE = Path(os.environ.get("TRACE", "/tmp/prompt.jsonl"))
_local = threading.local()

# Same useful instructions, no assumption about what the material is.
NEUTRAL = """You are answering a question from retrieved material. The fragments
may come from past conversations, from documents, or from both. Treat every
fragment as equally likely to hold the answer, wherever it sits in the list.

Read all of them. Combine facts across fragments when one alone is not enough.
Prefer the most specific detail available — a name, a title, a number — over a
general description. Report what was actually done, not what was proposed.

The material dates from around {reference_date}; calculate any time relative to
that date and use only dates stated in the text.

## Material
{context}

## Question
{question}

Answer in English, as briefly as the question allows. If the material does not
contain the answer, say so."""


def models():
    if not hasattr(_local, "m"):
        _local.m = (aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                            temperature=0.0),
                    aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                            temperature=0.0))
    return _local.m


def run_one(job):
    cond, question, gold, ctx, date = job
    model, judge = models()
    prompt = NEUTRAL.format(context=ctx, question=question, reference_date=date)
    for attempt in range(3):
        try:
            ans = str(model([{"role": "user",
                              "parts": [{"type": "text", "text": prompt}]}]))
            verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                        "text": JUDGE.format(question=question, answer=gold,
                                             response=ans)}]}]))
            break
        except Exception as exc:
            if attempt == 2:
                return {"cond": cond, "q": question, "ok": None,
                        "err": type(exc).__name__}
            time.sleep(2 * (attempt + 1))
    reason = ""
    m = re.search(r'"reasoning"\s*:\s*"(.*?)"', verdict, re.S)
    if m:
        reason = m.group(1).strip()
    return {"cond": cond, "q": question, "gold": gold, "ans": ans.strip(),
            "ok": extract_label(verdict), "reason": reason,
            "chars": len(ctx), "err": None}


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    src = Source(load_corpus())
    by_type = load_queries()

    mems = {}
    for ci in sorted(int(k) for k in cache):
        turns = convs[ci]["turns"]
        m = Memory(budget=BUDGET, stability=0,
                   external=src, external_share=0.3)
        for t in turns:
            m.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                     t["text"], when=t.get("date", ""))
        m.bounds = sorted({0} | set(cache[str(ci)]))
        mems[ci] = m

    by_cat = {}
    for ci in sorted(int(k) for k in cache):
        for q in convs[ci]["qa"]:
            if q.get("category") in SCORED:
                by_cat.setdefault(CATEGORY_NAMES[q["category"]], []).append((ci, q))
    # stratified() yields (category, item); the item here is the (ci, q) pair
    loco = [item for _, item in stratified(by_cat)][:N_LOCO]

    jobs = []
    for ci, q in loco:
        date = convs[ci]["turns"][0].get("date", "2023")
        r = mems[ci].compose(q["question"])
        ctx = "\n\n".join(p["text"] for msg in r["messages"][:-1]
                          for p in msg["parts"])
        jobs.append(("conversation, neutral prompt", q["question"], str(q["answer"]),
                     ctx, date))

    host = sorted(int(k) for k in cache)[0]
    host_date = convs[host]["turns"][0].get("date", "2023")
    kinds = ("inference_query", "comparison_query", "temporal_query")
    per = N_MH // len(kinds)
    for k in kinds:
        for q in by_type.get(k, [])[:per]:
            r = mems[host].compose(q["query"])
            ctx = "\n\n".join(p["text"] for msg in r["messages"][:-1]
                              for p in msg["parts"])
            jobs.append(("MultiHop, neutral prompt", q["query"], str(q["answer"]),
                         ctx, host_date))

    avg = statistics.mean(len(j[3]) for j in jobs) / 4
    bench.estimate((os.environ.get("MODEL", "claude-haiku-4-5"), len(jobs), avg),
                   (os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                    len(jobs), 400), cap=float(os.environ.get("CAP", 2.0)))
    bench.preflight(os.environ.get("MODEL", "claude-haiku-4-5"),
                    os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"))

    trace = bench.Trace(TRACE)
    rows = []
    with bench.lock():
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for f in as_completed([pool.submit(run_one, j) for j in jobs]):
                r = f.result()
                trace.add(r, ok=r.get("err") is None)
                if r.get("ok") is not None:
                    rows.append(r)
    trace.close()

    old = {}
    for line in Path("/tmp/universal.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("ok") is not None:
                old.setdefault(r["cond"], {})[r["q"]] = r["ok"]
    new = {}
    for r in rows:
        new.setdefault(r["cond"], {})[r["q"]] = r["ok"]

    print(f"\n{'':<26} {'their prompt':>11} {'neutral':>13} {'delta':>9} {'sigma':>6}")
    for label, a_key, b_key in (
            ("conversation questions", "conversation, with corpus", "conversation, neutral prompt"),
            ("MultiHop inside a conversation", "MultiHop inside a conversation", "MultiHop, neutral prompt")):
        a, b = old.get(a_key, {}), new.get(b_key, {})
        common = set(a) & set(b)
        if len(common) < 2:
            print(f"{label:<26} — no shared questions")
            continue
        d = [int(b[q]) - int(a[q]) for q in common]
        m = statistics.mean(d)
        sd = statistics.stdev(d)
        se = sd / math.sqrt(len(d)) if sd else 0.0
        print(f"{label:<26} {statistics.mean(a[q] for q in common):>10.1%} "
              f"{statistics.mean(b[q] for q in common):>12.1%} "
              f"{m*100:>+8.1f} {(m/se if se else 0):>6.1f}")

    ceil = old.get("MultiHop ceiling", {})
    b = new.get("MultiHop, neutral prompt", {})
    common = set(ceil) & set(b)
    if common:
        d = [int(b[q]) - int(ceil[q]) for q in common]
        m = statistics.mean(d)
        sd = statistics.stdev(d)
        se = sd / math.sqrt(len(d)) if sd else 0.0
        print(f"\nresidual cost of the conversation (neutral minus ceiling): "
              f"{m*100:+.1f} pp ±{se*100:.1f} ({(m/se if se else 0):+.1f} sigma)")
        print(f"  with their prompt it was -10.1 pp.")
    print(f"\nwritten to {TRACE}; time {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

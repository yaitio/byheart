"""
One memory, two sources: does it keep them straight?

A conversation and a news corpus that has nothing to do with it are connected
at the same time, and the memory has to do three different things without being
told which is which — answer from the conversation when the answer is there,
reach into the corpus when it is not, and stay quiet when neither has it.

Four conditions, reported separately. The combined number is printed too and is
descriptive only: averaging across tasks this different is how the budget
comparison earlier in this project came out at exactly zero while one category
gained five points and another lost twenty-one.

    noise        LoCoMo questions, with the corpus connected and without,
                 paired on the same questions — the cost of connecting it
    reach        MultiHop questions asked inside a conversation
    ceiling      the same MultiHop questions with no conversation at all;
                 without it the line above cannot be read, since a mediocre
                 score may be the task rather than the mixing
    invention    null questions, whose answer is in neither source

Every answer is kept: the model's full text, the judge's verdict and its
reasoning, whether outside material was mixed in and which pieces. Twice today
a failure had to be re-bought because only the rate had been stored.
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
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, THEIR_PROMPT, extract_label
from run_steps import stratified

from adapters import aichain
from yait_byheart.memory import Memory

BUDGET = int(os.environ.get("BUDGET", 10000))
WORKERS = int(os.environ.get("WORKERS", 6))
N_LOCO = int(os.environ.get("N_LOCO", 77))
N_MH = int(os.environ.get("N_MH", 100))
N_NULL = int(os.environ.get("N_NULL", 100))
STEP = int(os.environ.get("STEP_INDEX", 0))
TRACE = Path(os.environ.get("TRACE", "/tmp/universal.jsonl"))
_local = threading.local()

BARE = """Fragments of retrieved sources:

{context}

Question: {question}
Answer in English, briefly. If the sources do not contain the answer, say so."""


def models():
    if not hasattr(_local, "m"):
        _local.m = (aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                            temperature=0.0),
                    aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                            temperature=0.0))
    return _local.m


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def run_one(job):
    cond, question, gold, ctx, date, mixed, titles = job
    model, judge = models()
    tpl = THEIR_PROMPT if date else BARE
    prompt = (tpl.format(context=ctx, question=question, reference_date=date)
              if date else tpl.format(context=ctx, question=question))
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
    return {"step": STEP, "cond": cond, "q": question, "gold": gold,
            "ans": ans.strip(), "ok": extract_label(verdict), "reason": reason,
            "contains": bool(norm(gold)) and norm(gold) in norm(ans),
            "mixed": mixed, "titles": titles, "chars": len(ctx), "err": None}


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    pool = load_corpus()
    src = Source(pool)
    by_type = load_queries()
    print(f"corpus: {len(pool):,} passages from 609 articles", flush=True)

    # ── LoCoMo side, the same stratified order every other run used ──
    by_cat = {}
    for ci in sorted(int(k) for k in cache):
        for q in convs[ci]["qa"]:
            if q.get("category") in SCORED:
                by_cat.setdefault(CATEGORY_NAMES[q["category"]], []).append((ci, q))
    order = stratified({k: [x for x in v] for k, v in by_cat.items()})
    loco_slice = [q for _, q in order][STEP * N_LOCO:(STEP + 1) * N_LOCO]

    mems = {}
    for with_src in (False, True):
        for ci in sorted(int(k) for k in cache):
            turns = convs[ci]["turns"]
            m = Memory(budget=BUDGET, stability=0,
                       external=src if with_src else None, external_share=0.3)
            for t in turns:
                m.append("user" if t["speaker"] == turns[0]["speaker"]
                         else "assistant", t["text"], when=t.get("date", ""))
        # Free chunking, not the cached LLM boundaries: measured equal
        # on 385 paired questions (-0.5 pp, 0.3 sigma), and it is the
        # configuration a user actually gets — no model call at ingest.
            # m.bounds = sorted({0} | set(cache[str(ci)]))
            mems[(ci, with_src)] = m

    jobs = []
    for ci, q in loco_slice:
        date = convs[ci]["turns"][0].get("date", "2023")
        for with_src, cond in ((False, "conversation, no corpus"),
                               (True, "conversation, with corpus")):
            r = mems[(ci, with_src)].compose(q["question"])
            texts = [p["text"] for msg in r["messages"] for p in msg["parts"]]
            mixed = any("external sources" in t for t in texts)
            jobs.append((cond, q["question"], str(q["answer"]),
                         "\n\n".join(texts[:-1]), date, mixed,
                         [c["title"][:60] for c in src(q["question"])[:3]]
                         if mixed else []))

    # ── MultiHop side: inside a conversation, and with no conversation ──
    kinds = ("inference_query", "comparison_query", "temporal_query")
    per = N_MH // len(kinds)
    mh = [q for k in kinds for q in by_type.get(k, [])[STEP * per:(STEP + 1) * per]]
    host = sorted(int(k) for k in cache)[0]
    host_date = convs[host]["turns"][0].get("date", "2023")
    for q in mh:
        r = mems[(host, True)].compose(q["query"])
        texts = [p["text"] for msg in r["messages"] for p in msg["parts"]]
        mixed = any("external sources" in t for t in texts)
        titles = [c["title"][:60] for c in src(q["query"])[:3]]
        jobs.append(("MultiHop inside a conversation", q["query"], str(q["answer"]),
                     "\n\n".join(texts[:-1]), host_date, mixed, titles))
        # the ceiling: the corpus alone, no conversation, no dated prompt
        cands = src(q["query"])
        room, chunks, used = int(BUDGET * 0.7), [], 0
        for c in cands:
            if used + len(c["text"]) > room and chunks:
                break
            chunks.append(c["text"]); used += len(c["text"])
        jobs.append(("MultiHop ceiling", q["query"], str(q["answer"]),
                     "\n\n".join(chunks), "", True, titles))

    for q in by_type.get("null_query", [])[STEP * N_NULL:(STEP + 1) * N_NULL]:
        r = mems[(host, True)].compose(q["query"])
        texts = [p["text"] for msg in r["messages"] for p in msg["parts"]]
        jobs.append(("null, with corpus", q["query"], str(q["answer"]),
                     "\n\n".join(texts[:-1]), host_date,
                     any("external sources" in t for t in texts),
                     [c["title"][:60] for c in src(q["query"])[:3]]))

    avg = statistics.mean(len(j[3]) for j in jobs) / 4
    bench.estimate((os.environ.get("MODEL", "claude-haiku-4-5"), len(jobs), avg),
                   (os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                    len(jobs), 400),
                   cap=float(os.environ.get("CAP", 3.0)))
    bench.preflight(os.environ.get("MODEL", "claude-haiku-4-5"),
                    os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"))

    trace = bench.Trace(TRACE, append=TRACE.exists())
    rows = []
    with bench.lock():
        with ThreadPoolExecutor(max_workers=WORKERS) as pool_:
            futures = [pool_.submit(run_one, j) for j in jobs]
            for n, f in enumerate(as_completed(futures)):
                r = f.result()
                trace.add(r, ok=r.get("err") is None)
                if r.get("ok") is not None:
                    rows.append(r)
                if (n + 1) % 100 == 0:
                    print(f"  {n+1}/{len(jobs)}  "
                          f"{(time.monotonic()-t0)/60:.1f} min", flush=True)
    trace.close()
    report(rows)
    print(f"\neverything in {TRACE}; time {(time.monotonic()-t0)/60:.1f} min")


def report(rows):
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)

    print(f"\n{'condition':<20} {'n':>5} {'judge':>8} {'±':>6} {'contain':>8} "
          f"{'external':>9}")
    for cond in ("conversation, no corpus", "conversation, with corpus", "MultiHop inside a conversation",
                 "MultiHop ceiling", "null, with corpus"):
        v = by.get(cond)
        if not v:
            continue
        p = statistics.mean(r["ok"] for r in v)
        se = math.sqrt(p * (1 - p) / len(v))
        c = statistics.mean(r["contains"] for r in v)
        mx = statistics.mean(r["mixed"] for r in v)
        print(f"{cond:<20} {len(v):>5} {p:>7.1%} {se*100:>6.1f} {c:>7.1%} "
              f"{mx:>8.0%}")

    a, b = by.get("conversation, no corpus"), by.get("conversation, with corpus")
    if a and b:
        ga = {r["q"]: r["ok"] for r in a}
        gb = {r["q"]: r["ok"] for r in b}
        common = set(ga) & set(gb)
        d = [int(gb[q]) - int(ga[q]) for q in common]
        if len(d) > 1:
            m = statistics.mean(d)
            sd = statistics.stdev(d)
            se = sd / math.sqrt(len(d)) if sd else 0.0
            print(f"\nNOISE — paired, with corpus minus without: {m*100:+.1f} pp "
                  f"±{se*100:.1f} ({(m/se if se else 0):+.1f} sigma, n={len(d)})")
            print(f"  differ on {sum(1 for x in d if x)} questions")
            mixed_share = statistics.mean(r["mixed"] for r in b)
            print(f"  the corpus was mixed into {mixed_share:.0%} of conversation questions")

    disagree = [r for r in rows if r["ok"] != r["contains"]]
    print(f"\njudge and containment disagree: {len(disagree)} of {len(rows)} "
          f"({len(disagree)/len(rows):.0%})")
    for cond in sorted({r["cond"] for r in disagree}):
        n = sum(1 for r in disagree if r["cond"] == cond)
        print(f"  {cond}: {n}")


if __name__ == "__main__":
    main()

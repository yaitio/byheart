"""
J-score on the whole of LoCoMo, not a sample of it.

The sampled run scored 120 questions, twenty per conversation, and landed at
88.3 against Mem0's published 92.5. That is not yet a comparison: the sample's
category mix is its own — 67 of 120 single-hop — while their number is over the
full set with different proportions. Same scale, different populations.

So this scores every question in categories 1-4: all 1536 of them, on the same
rubric, with the same two prompts. What it adds over the sample is not accuracy
of the mean — 120 already put the standard error at 2.9 points — but the right
to put our number next to theirs without a caveat about who was asked what.

Run concurrently, because sequentially it is three and a half hours, and with a
clock, because a bench whose duration is unknown gets re-run blind.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo
from run_jscore import (CATEGORY_NAMES, JUDGE, PLAIN_PROMPT, SCORED,
                        THEIR_PROMPT, extract_label)

from adapters import aichain
from yait_byheart.memory import Memory

WORKERS = int(os.environ.get("WORKERS", 6))
BUDGET = int(os.environ.get("BUDGET", 10000))
COVERAGE = float(os.environ.get("COVERAGE", 1.0))
# Both prompts scored the same twice, at n=120 and again at n=461, so
# running both a third time buys nothing and doubles the bill.
PROMPTS = os.environ.get("PROMPTS", "both")
_local = threading.local()


def models():
    """One model per thread: the adapters are not documented as thread-safe."""
    if not hasattr(_local, "m"):
        _local.m = (aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                            temperature=0.0),
                    aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                            temperature=0.0))
    return _local.m


def ask(text):
    return str(text)


def score_one(job):
    """One (question, prompt) pair: answer it, judge it, return the verdict."""
    q, ctx, date, name, tpl = job
    model, judge = models()
    prompt = (tpl.format(context=ctx, question=q["question"], reference_date=date)
              if "{reference_date}" in tpl
              else tpl.format(context=ctx, question=q["question"]))
    for attempt in range(3):
        try:
            ans = str(model([{"role": "user",
                              "parts": [{"type": "text", "text": prompt}]}]))
            verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                        "text": JUDGE.format(question=q["question"],
                                             answer=q["answer"], response=ans)}]}]))
            return name, CATEGORY_NAMES[q["category"]], extract_label(verdict), None
        except Exception as exc:
            if attempt == 2:
                # None, not False. A call that never happened is not a wrong
                # answer, and scoring it as one turns an outage into a low
                # score that reads exactly like a real result — which is how
                # this run was nearly reported after the credits ran out.
                return name, CATEGORY_NAMES[q["category"]], None, type(exc).__name__
            time.sleep(2 * (attempt + 1))


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)

    # Sampling is stratified by category, not uniform over questions. A
    # uniform sample of 30 % would carry its own category mix and the total
    # would have to be reweighted before it could sit next to a published
    # number; drawing 30 % of each category instead keeps the corpus's own
    # proportions, so the result is directly comparable as measured.
    keep = None
    if COVERAGE < 1.0:
        by_cat = {}
        for ci in sorted(int(k) for k in cache):
            for q in convs[ci]["qa"]:
                if q.get("category") in SCORED:
                    by_cat.setdefault(q["category"], []).append(id(q))
        rng = __import__("random").Random(7)
        keep = set()
        for cat, ids in sorted(by_cat.items()):
            keep |= set(rng.sample(ids, max(2, round(len(ids) * COVERAGE))))
        print(f"coverage {COVERAGE:.0%}, stratified by category: "
              f"{len(keep)} of {sum(len(v) for v in by_cat.values())} questions",
              flush=True)

    jobs = []
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        turns = c["turns"]
        mem = Memory(budget=BUDGET, stability=0)
        for t in turns:
            mem.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                       t["text"], when=t.get("date", ""))
        mem.bounds = sorted({0} | set(cache[str(ci)]))
        date = turns[0].get("date", "2023")
        for q in c["qa"]:
            if q.get("category") not in SCORED:
                continue
            if keep is not None and id(q) not in keep:
                continue
            msgs = mem.compose(q["question"])["messages"]
            ctx = "\n\n".join(p["text"] for m in msgs[:-1] for p in m["parts"])
            pair = [("their prompt", THEIR_PROMPT), ("plain prompt", PLAIN_PROMPT)]
            if PROMPTS == "their":
                pair = pair[:1]
            elif PROMPTS == "plain":
                pair = pair[1:]
            for name, tpl in pair:
                jobs.append((q, ctx, date, name, tpl))

    n_prompts = 2 if PROMPTS == "both" else 1
    print(f"J-score: {len(jobs)//n_prompts} questions, {len(jobs)} calls, "
          f"{WORKERS} workers, budget {BUDGET}", flush=True)
    print(f"contexts assembled in {time.monotonic()-t0:.0f} s\n", flush=True)

    # Every verdict goes to disk as it arrives. The first version of this run
    # held forty-five minutes of scoring in memory and printed only at the end;
    # it was interrupted at 1400 of 3072 and every one of those results was
    # lost. A long bench has to be resumable from whatever it reached.
    trace = Path(os.environ.get("TRACE", "/tmp/jscore_full.jsonl")).open("w")

    results, errors, done, lost = {}, {}, 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(score_one, j) for j in jobs]
        for f in as_completed(futures):
            name, cat, ok, err = f.result()
            trace.write(json.dumps({"prompt": name, "cat": cat, "ok": ok,
                                    "err": err}) + "\n")
            trace.flush()
            if ok is None:
                lost += 1
            else:
                results.setdefault(name, {}).setdefault(cat, []).append(ok)
            if err:
                errors[err] = errors.get(err, 0) + 1
            done += 1
            if done % 200 == 0:
                el = time.monotonic() - t0
                print(f"  {done}/{len(jobs)}  {el/60:.1f} min  "
                      f"remaining ~{el/done*(len(jobs)-done)/60:.0f} min", flush=True)

    print(f"\n{'category':<14} " + " ".join(f"{k:>18}" for k in results))
    for cat in sorted({c for r in results.values() for c in r}):
        row = []
        for name in results:
            v = results[name].get(cat, [])
            row.append(f"{sum(v)/len(v)*100:>5.1f}% (n={len(v)})" if v else "—")
        print(f"{cat:<14} " + " ".join(f"{c:>18}" for c in row))
    print(f"{'TOTAL':<14} " + " ".join(
        f"{statistics.mean([x for v in r.values() for x in v])*100:>11.1f}%      "
        for r in results.values()))
    if lost:
        share = lost / len(jobs)
        print(f"\nunscored due to failures: {lost} of {len(jobs)} ({share:.1%})")
        print(f"  {errors}")
        if share > 0.02:
            print("\n  WARNING: more than 2 % — the numbers above are incomplete and "
                  "not comparable with published numbers.")
    print(f"\nMem0's published LoCoMo claim: 92.5 (J-score, same scale, full set)")
    print(f"time: {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

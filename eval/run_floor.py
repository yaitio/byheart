"""
What does LoCoMo score with no memory at all?

Two categories came back with recall and correctness pointing opposite ways:
open-domain retrieved its evidence 44 % of the time and was judged right 100 %,
multi-hop retrieved 50 % and was judged right 84 %. A memory cannot answer more
often than it retrieves unless something other than the memory is answering.

Two candidates, and this separates them. Either the judge's rubric is loose
enough to pass an answer that only sounds right — it is deliberately generous,
one correct item out of a list is enough — or the model already knows, because
open-domain questions ask about the world rather than about the conversation.

The test is to take the memory away entirely and score what is left. Whatever a
category scores here, it was never measuring memory: that part of the number
belongs to the model, and belongs to every competitor's number too.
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
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, extract_label

from adapters import aichain

WORKERS = int(os.environ.get("WORKERS", 3))
PER_CAT = int(os.environ.get("PER_CAT", 80))
_local = threading.local()

# No context, and no pretence that there is any. The model is told the source
# is missing rather than handed an empty block, so it answers from what it
# knows instead of hunting a container that is not there.
VOID = """You are asked about a conversation you do not have access to.

Question: {question}

Answer in English, briefly. If you cannot know, say so."""


def models():
    if not hasattr(_local, "m"):
        _local.m = (aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                            temperature=0.0),
                    aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                            temperature=0.0))
    return _local.m


def score_one(q):
    model, judge = models()
    cat = CATEGORY_NAMES[q["category"]]
    for attempt in range(3):
        try:
            ans = str(model([{"role": "user", "parts": [{"type": "text",
                       "text": VOID.format(question=q["question"])}]}]))
            verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                        "text": JUDGE.format(question=q["question"],
                                             answer=q["answer"], response=ans)}]}]))
            return cat, extract_label(verdict), ans[:100]
        except Exception:
            if attempt == 2:
                return cat, False, "(failure)"
            time.sleep(2 * (attempt + 1))


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    rng = __import__("random").Random(7)

    by_cat = {}
    for ci in sorted(int(k) for k in cache):
        for q in convs[ci]["qa"]:
            if q.get("category") in SCORED:
                by_cat.setdefault(q["category"], []).append(q)
    probes = [q for c, qs in sorted(by_cat.items())
              for q in rng.sample(qs, min(PER_CAT, len(qs)))]

    print(f"floor check: {len(probes)} questions with no context at all, "
          f"{WORKERS} workers", flush=True)
    print("  " + ", ".join(f"{CATEGORY_NAMES[c]}: {min(PER_CAT, len(qs))}"
                           for c, qs in sorted(by_cat.items())) + "\n", flush=True)

    out, samples, done = {}, {}, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for f in as_completed([pool.submit(score_one, q) for q in probes]):
            cat, ok, ans = f.result()
            out.setdefault(cat, []).append(ok)
            if ok:
                samples.setdefault(cat, []).append(ans)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(probes)}  "
                      f"{(time.monotonic()-t0)/60:.1f} min", flush=True)

    print(f"\n{'category':<14} {'guessed':>9} {'of':>5}   share")
    for cat in sorted(out):
        v = out[cat]
        print(f"{cat:<14} {sum(v):>9} {len(v):>5}   {sum(v)/len(v):>6.1%}")
    allv = [x for v in out.values() for x in v]
    print(f"{'TOTAL':<14} {sum(allv):>9} {len(allv):>5}   {statistics.mean(allv):>6.1%}")

    print("\nwhat the model said and the judge accepted:")
    for cat in sorted(samples):
        for s in samples[cat][:2]:
            print(f"  [{cat}] {s.strip()[:96]}")
    print(f"\ntime: {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

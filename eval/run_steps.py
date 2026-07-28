"""
Scoring in slices, with a stopping rule fixed before the first call.

Two runs were launched here at full coverage and both were killed part-way,
having answered nothing. The arithmetic afterwards showed the first slice would
have been enough: separating our rate from a competitor's published 92.5 needs
about fifty questions, and every level of coverage from 5 % upward puts the
claim outside the interval. The corpus was never the unit of work; the question
was, and the question was already answered.

So this walks the corpus in slices of a few per cent and reports the cumulative
estimate after each. Two things make that honest rather than a way to stop at a
flattering number:

**The order is stratified in every prefix.** Categories are interleaved in
proportion, so the first slice has the corpus's own mix and so does every slice
after it. A plain shuffle gives a prefix whatever mix it happens to draw, and
the per-category rates — which is where this project's one bad projection came
from — would swing between steps for no reason.

**The stopping rule is stated up front and checked, not eyeballed.** Stopping
"when the metric stops moving" is exactly how a run gets stopped at the moment
it happens to look good. Two criteria are printed after every slice:

    decided    the interval no longer contains the claim being tested against
    settled    the cumulative estimate moved by less than its own standard
               error for two slices running

Neither ends the run by itself — they are reported and the decision is the
reader's — but they are computed the same way every time and cannot be
computed after seeing the answer.

**Comparisons are paired.** With ``CONFIGS`` naming more than one setup, every
question is scored under each, and the difference is taken per question. A five
point effect needs about 139 questions paired against roughly 462 as two
independent runs: the same conclusion for a fifth of the money, because the
variance between questions cancels instead of adding.
"""

from __future__ import annotations

import json
import math
import os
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
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, THEIR_PROMPT, extract_label

from adapters import aichain
from yait_byheart.memory import Memory

STEP = float(os.environ.get("STEP", 0.05))
MAX_COVER = float(os.environ.get("MAX_COVER", 0.30))
BUDGET = int(os.environ.get("BUDGET", 10000))
WORKERS = int(os.environ.get("WORKERS", 6))
CLAIM = float(os.environ.get("CLAIM", 0.925))
MODEL = os.environ.get("MODEL", "claude-haiku-4-5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6")
TRACE = Path(os.environ.get("TRACE", "/tmp/steps.jsonl"))
RESUME = os.environ.get("RESUME", "1") != "0"

# One prompt. Both were scored twice, at n=120 and n=461, and agreed to within
# a third of a point each time; a third run of the pair would buy nothing and
# double the bill.
PROMPT = THEIR_PROMPT

# name → keyword arguments differing from the default. More than one entry
# turns the run into a paired comparison over identical questions.
CONFIGS = json.loads(os.environ.get("CONFIGS", '{"memory": {}}'))

_local = threading.local()


def models():
    if not hasattr(_local, "m"):
        _local.m = (aichain(MODEL, temperature=0.0),
                    aichain(JUDGE_MODEL, temperature=0.0))
    return _local.m


def stratified(by_cat: dict) -> list:
    """
    Order questions so that every prefix carries the corpus's category mix.

    Each category is laid on the unit interval at its own even spacing and the
    whole is sorted by position; a category holding half the corpus lands in
    every other slot, one holding a twentieth lands in one slot in twenty. Any
    cut through the result is proportional without having to be re-sampled.
    """
    placed = []
    for cat, qs in sorted(by_cat.items()):
        for i, q in enumerate(qs):
            placed.append(((i + 0.5) / len(qs), cat, q))
    placed.sort(key=lambda x: x[0])
    return [(cat, q) for _, cat, q in placed]


def _already(path) -> int:
    """
    Questions already on disk for the configurations being asked for.

    Counted over ``CONFIGS``, not over whatever the file happens to contain. A
    configuration added to the comparison starts at zero and has to pull the
    minimum down to zero with it; taking the minimum over the file's own keys
    instead reports a run as fully paid for when two thirds of it has not been
    run, which is how a $0.00 estimate preceded a full re-run that emptied the
    account.
    """
    if not (RESUME and Path(path).exists()):
        return 0
    per: dict = {name: set() for name in CONFIGS}
    stale: set = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") is None:
            continue
        if r["cfg"] in per:
            per[r["cfg"]].add(r["q"])
        else:
            stale.add(r["cfg"])
    if stale:
        # Renaming a configuration silently invalidates every result stored
        # under the old name. Saying so costs a line; discovering it costs a
        # re-run of the whole comparison.
        print(f"  WARNING: the trace holds configurations absent from CONFIGS: "
              f"{sorted(stale)}.\n  If this is a rename, their results "
              f"will NOT be reused and everything will be re-bought.",
              flush=True)
    return min((len(v) for v in per.values()), default=0)


def score(job):
    cfg, cat, q, ctx, date = job
    model, judge = models()
    prompt = PROMPT.format(context=ctx, question=q["question"],
                           reference_date=date)
    for attempt in range(3):
        try:
            ans = str(model([{"role": "user",
                              "parts": [{"type": "text", "text": prompt}]}]))
            verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                        "text": JUDGE.format(question=q["question"],
                                             answer=q["answer"],
                                             response=ans)}]}]))
            return cfg, cat, q["question"], extract_label(verdict), None
        except Exception as exc:
            if attempt == 2:
                return cfg, cat, q["question"], None, type(exc).__name__
            time.sleep(2 * (attempt + 1))


def contexts(convs, cache, cfg_kwargs):
    """
    Compose every question's context once per configuration.

    ``free: true`` in a configuration leaves the memory's own boundaries alone
    instead of overwriting them with the cached LLM segmentation. That override
    is why every number this project has ever produced belongs to a memory
    someone had already segmented with a model — the free path was never
    scored, and it is the one a user actually gets.
    """
    cfg_kwargs = dict(cfg_kwargs)
    free = bool(cfg_kwargs.pop("free", False))
    out = {}
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        turns = c["turns"]
        mem = Memory(**{"budget": BUDGET, "stability": 0,
                        **cfg_kwargs})
        for t in turns:
            mem.append("user" if t["speaker"] == turns[0]["speaker"]
                       else "assistant", t["text"], when=t.get("date", ""))
        if not free:
            mem.bounds = sorted({0} | set(cache[str(ci)]))
        date = turns[0].get("date", "2023")
        for q in c["qa"]:
            if q.get("category") in SCORED:
                msgs = mem.compose(q["question"])["messages"]
                out[q["question"]] = (
                    "\n\n".join(p["text"] for m in msgs[:-1] for p in m["parts"]),
                    date)
    return out


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)

    by_cat = {}
    for ci in sorted(int(k) for k in cache):
        for q in convs[ci]["qa"]:
            if q.get("category") in SCORED:
                by_cat.setdefault(CATEGORY_NAMES[q["category"]], []).append(q)
    order = stratified(by_cat)
    total = len(order)
    per_step = max(1, round(total * STEP))
    steps = math.ceil(min(MAX_COVER, 1.0) * total / per_step)

    print(f"corpus of {total} questions, step {STEP:.0%} = {per_step}, "
          f"up to {MAX_COVER:.0%} = {steps} steps", flush=True)
    print(f"configurations: {', '.join(CONFIGS)}"
          + ("  (paired comparison)" if len(CONFIGS) > 1 else ""), flush=True)

    ctx = {name: contexts(convs, cache, kw) for name, kw in CONFIGS.items()}

    # Priced from the contexts that were actually composed. A constant would
    # be wrong by more than double the moment a configuration changes the
    # budget, which is exactly what the budget comparison does — and an
    # estimate that is wrong in the cheap direction is the one that lets a
    # run start that should not have.
    left = max(0, per_step * steps - _already(TRACE))
    legs = []
    for name in CONFIGS:
        avg = round(statistics.mean(len(c) for c, _ in ctx[name].values()) / 4)
        legs.append((MODEL, left, avg + len(PROMPT) // 4))
        print(f"  context for {name!r}: ~{avg:,} tokens", flush=True)
    legs.append((JUDGE_MODEL, left * len(CONFIGS), 400))
    bench.estimate(*legs, cap=float(os.environ.get("CAP", 5.0)))
    bench.preflight(MODEL, JUDGE_MODEL)

    # Pick up where an earlier run stopped. Slices are cumulative and the order
    # is fixed, so a question already judged under a configuration is the same
    # question with the same context; re-scoring it would cost money to learn
    # what is on disk. Raising MAX_COVER after reading a step is the normal way
    # this protocol is used, and without this it re-buys every step below.
    seen: dict = {name: {} for name in CONFIGS}      # question → (cat, ok)
    done_before = 0
    if RESUME and TRACE.exists():
        for line in TRACE.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok") is not None and r["cfg"] in seen:
                seen[r["cfg"]][r["q"]] = (r["cat"], r["ok"])
        done_before = min((len(v) for v in seen.values()), default=0)
        if done_before:
            print(f"resuming from the trace: already scored {done_before} questions "
                  f"per configuration", flush=True)

    trace = bench.Trace(TRACE, append=RESUME)
    history: list = []

    with bench.lock():
        for step in range(steps):
            slice_ = order[step * per_step:(step + 1) * per_step]
            jobs = [(name, cat, q, *ctx[name][q["question"]])
                    for name in CONFIGS for cat, q in slice_
                    if q["question"] not in seen[name]]
            if not jobs:
                print(f"step {step+1}/{steps}: already scored, skipping",
                      flush=True)
                history.append(summarise(seen, history))
                continue
            with ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for f in as_completed([pool.submit(score, j) for j in jobs]):
                    cfg, cat, question, ok, err = f.result()
                    trace.add({"step": step, "cfg": cfg, "cat": cat,
                               "q": question, "ok": ok, "err": err},
                              ok=err is None)
                    if ok is not None:
                        seen[cfg][question] = (cat, ok)

            done = (step + 1) * per_step
            print(f"\n{'='*66}\nstep {step+1}/{steps} — {done} questions "
                  f"({done/total:.0%} of the corpus), {(time.monotonic()-t0)/60:.1f} min")
            history.append(summarise(seen, history))

    trace.close()
    print(f"\ntrace: {TRACE}")


def summarise(seen: dict, history: list) -> dict:
    """Cumulative rates, movement since the previous slice, and the two rules."""
    out = {}
    for cfg, got in seen.items():
        cells: dict = {}
        for cat, ok in got.values():
            cells.setdefault(cat, []).append(ok)
        flat = [ok for _, ok in got.values()]
        if not flat:
            continue
        p = statistics.mean(flat)
        se = math.sqrt(p * (1 - p) / len(flat))
        out[cfg] = {"p": p, "se": se, "n": len(flat),
                    "cells": {k: statistics.mean(v) for k, v in cells.items()},
                    "sizes": {k: len(v) for k, v in cells.items()}}

    for cfg, r in out.items():
        prev = history[-1].get(cfg) if history else None
        move = f"{(r['p']-prev['p'])*100:+.1f}" if prev else "—"
        print(f"\n  {cfg}: {r['p']:.1%}  ±{r['se']*100:.1f}  n={r['n']}  "
              f"step delta {move}")
        print("    " + "  ".join(
            f"{k} {v:.0%}({r['sizes'][k]})" for k, v in sorted(r["cells"].items())))

        solved = abs(CLAIM - r["p"]) > 1.96 * r["se"]
        settled = (prev is not None and len(history) >= 2
                   and abs(r["p"] - prev["p"]) < r["se"]
                   and abs(prev["p"] - history[-2][cfg]["p"]) < prev["se"])
        print(f"    decided against {CLAIM:.1%}: "
              f"{'YES, the claim is outside the interval' if solved else 'no, still inside'}")
        print(f"    settled: "
              f"{'YES, two consecutive steps moved less than the error' if settled else 'no'}")

    # Paired differences, each against the first configuration, on whatever
    # questions both of them answered. Every comparison is against the same
    # baseline rather than against a neighbour, so a curve over three or more
    # settings reads as one shape instead of a chain of hops.
    names = list(out)
    for b in names[1:]:
        a = names[0]
        common = set(seen[a]) & set(seen[b])
        d = [int(seen[b][q][1]) - int(seen[a][q][1]) for q in common]
        if len(d) < 2:
            continue
        m = statistics.mean(d)
        sd = statistics.stdev(d)
        se = sd / math.sqrt(len(d)) if sd else 0.0
        print(f"\n  paired, {b} minus {a}: {m*100:+.1f} pp "
              f"±{se*100:.1f}  ({(m/se if se else 0):+.1f} sigma, n={len(d)})")
        print(f"    differ on {sum(1 for x in d if x)} questions out of "
              f"{len(d)} — they carry all of the signal")
        cells: dict = {}
        for q in common:
            cells.setdefault(seen[a][q][0], []).append(
                int(seen[b][q][1]) - int(seen[a][q][1]))
        print("    by category: " + "  ".join(
            f"{k} {statistics.mean(v)*100:+.0f}({len(v)})"
            for k, v in sorted(cells.items())))
    return out


if __name__ == "__main__":
    main()

"""
Rule 3, measured against a real prompt cache instead of an argument.

The rule says: do not recompute the selection every turn, because the middle of
the message array then changes every turn, and a changed middle costs the cache
more than the tokens it saves. Every part of that has been asserted here and
none of it measured. The reasoning is a chain of three claims, and the middle
one has never been checked at all:

  1. recomputing relevance changes the selection            (offline, checkable)
  2. a changed selection invalidates the provider's cache   (never checked)
  3. the invalidation costs more than the tokens it saves   (arithmetic on 1-2)

Claim 2 is the load-bearing one and the only one requiring the provider. So the
run replays a conversation turn by turn, twice — once with the rule on, once
with it off — sending each composed prompt for real and recording what the
provider says it cached. Then the two are put side by side: a turn where the
memory reported a reselection should be a turn where the cache read drops to
nothing. If reselections and cache misses do not line up, the rule is protecting
against something that does not happen.

Costs are reported in effective tokens — cached reads at a tenth, writes at
1.25x — because the point of the rule is a bill, not a token count.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo

from yait_byheart.memory import Memory

# Haiku will not cache a prefix below 2048 tokens, so the budget here is larger
# than the retrieval benches use. Measuring cache behaviour under the cache's
# own minimum is how the first cost bench of this project produced a null
# result and nearly got believed.
BUDGET = int(os.environ.get("BUDGET", 24000))
TURNS = int(os.environ.get("TURNS", 30))
KEEP = int(os.environ.get("KEEP", 6))
MODEL = os.environ.get("MODEL", "claude-haiku-4-5")
WRITE, READ = 1.25, 0.10


def send(model_name, messages, cache):
    from yait_aichain import Model, Skill
    m = Model(model_name, options={"temperature": 0.0, "max_tokens": 8,
                                   "cache_control": cache})
    skill = Skill(model=m, input={"messages": messages})
    skill.run()
    u = skill.last_usage
    return {"in": u.input_tokens, "write": u.cache_write_tokens,
            "read": u.cache_read_tokens}


def replay(turns, bounds, stability, cache, start):
    """Walk the conversation forward, composing and sending at every turn."""
    mem = Memory(budget=BUDGET, stability=stability)
    for t in turns[:start]:
        mem.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                   t["text"], when=t.get("date", ""))
        # Free chunking, not the cached LLM boundaries: measured equal
        # on 385 paired questions (-0.5 pp, 0.3 sigma), and it is the
        # configuration a user actually gets — no model call at ingest.
    # mem.bounds = sorted({0} | {b for b in bounds if b < start})

    rows = []
    for t in turns[start:start + TURNS]:
        role = "user" if t["speaker"] == turns[0]["speaker"] else "assistant"
        mem.append(role, t["text"], when=t.get("date", ""))
        # Free chunking, not the cached LLM boundaries: measured equal
        # on 385 paired questions (-0.5 pp, 0.3 sigma), and it is the
        # configuration a user actually gets — no model call at ingest.
        # mem.bounds = sorted({0} | {b for b in bounds if b < len(mem.turns)})
        r = mem.compose(t["text"])
        # Tell the client where the stable prefix ends instead of letting it
        # guess the second-to-last message, which sits past the moving part.
        at = r.get("stable_upto", -1)
        try:
            u = send(MODEL, r["messages"], at if (cache and at >= 0) else cache)
        except Exception as exc:
            print(f"    failure: {type(exc).__name__}", flush=True)
            break
        rows.append({"reselected": r["reselected"], "chars": r["chars"],
                     "selected": r.get("selected", 0), **u})
    return rows


def summarise(name, rows):
    if not rows:
        return None
    eff = sum(r["in"] + r["write"] * WRITE + r["read"] * READ for r in rows)
    raw = sum(r["in"] + r["write"] + r["read"] for r in rows)
    print(f"{name:<26} {len(rows):>5} {sum(r['reselected'] for r in rows):>8} "
          f"{raw:>10,} {eff:>12,.0f} {sum(r['read'] for r in rows):>11,}")
    return eff


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    ci = sorted(int(k) for k in cache)[0]
    turns, bounds = convs[ci]["turns"], sorted(set(cache[str(ci)]))
    start = max(bounds[len(bounds) // 2], 60)

    print(f"conversation {ci}: {len(turns)} turns, {len(bounds)} segments; "
          f"replaying {TURNS} turns from turn {start}", flush=True)
    print(f"model {MODEL}, budget {BUDGET:,} chars\n", flush=True)

    print(f"{'condition':<26} {'turns':>5} {'resel.':>8} {'raw':>10} "
          f"{'effective':>12} {'cached':>11}")

    runs = {}
    for label, stability, use_cache in (
            ("no cache, rule 3 on", 0.7, False),
            ("cache, rule 3 off", 0.0, True),
            ("cache, rule 3 on", 0.7, True)):
        rows = replay(turns, bounds, stability, use_cache, start)
        runs[label] = rows
        summarise(label, rows)

    # The direct test of claim 2: line up the turns the memory called a
    # reselection against the turns the provider actually failed to cache.
    print("\nDO RESELECTIONS LINE UP WITH CACHE MISSES")
    for label in ("cache, rule 3 off", "cache, rule 3 on"):
        rows = runs.get(label) or []
        if len(rows) < 2:
            continue
        later = rows[1:]           # the first turn can only be a write
        hit = [r for r in later if r["read"] > 0]
        miss = [r for r in later if r["read"] == 0]
        resel_on_miss = sum(r["reselected"] for r in miss)
        resel_on_hit = sum(r["reselected"] for r in hit)
        print(f"  {label}")
        print(f"    hits {len(hit):>3}, of them after a reselection "
              f"{resel_on_hit:>3}")
        print(f"    misses  {len(miss):>3}, of them after a reselection "
              f"{resel_on_miss:>3}")
        if miss:
            print(f"    share of misses explained by a reselection: "
                  f"{resel_on_miss/len(miss):.0%}")

    a = runs.get("cache, rule 3 off")
    b = runs.get("cache, rule 3 on")
    if a and b:
        ea = sum(r["in"] + r["write"] * WRITE + r["read"] * READ for r in a)
        eb = sum(r["in"] + r["write"] * WRITE + r["read"] * READ for r in b)
        n = min(len(a), len(b))
        print(f"\nrule 3 changes the bill by {(eb-ea)/ea:+.1%} "
              f"({ea/n:,.0f} → {eb/n:,.0f} effective tokens per turn)")
        print(f"average context: rule off {statistics.mean(r['chars'] for r in a):,.0f} "
              f"chars, rule on {statistics.mean(r['chars'] for r in b):,.0f}")
    print(f"\ntime: {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

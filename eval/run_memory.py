"""
The agreed memory, run end to end on both benchmarks.

No external sources and no embeddings: BM25 only, which is the cheapest thing
that works and the one the earlier runs showed sufficient on monolingual
corpora — 96 % Recall@15 on LongMemEval, 0.844 evidence recall on LoCoMo.

Both benchmarks are scored without a judge model. LoCoMo annotates the dialogue
ids that hold each answer; LongMemEval annotates the sessions. So the question
in both cases is the same and is a set intersection: of everything the memory
chose to send, did the material containing the answer survive — and at what
size. Answer correctness is deliberately not measured here, because the last
attempt to measure it collapsed on substring matching across two languages;
recall of the evidence is what this memory controls.

Segments come free on both: LoCoMo from the cached LLM segmentation,
LongMemEval from its own session boundaries. Nothing here spends a model call.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo

from yait_byheart.memory import Memory

DATA = Path(__file__).resolve().parent / "data"
# Both benchmarks ask independent questions against a frozen history, so
# neither the recent-turns window nor the stability rule applies: there is
# no conversation for a question to continue. They are switched off here so
# the comparison measures retrieval and not two mechanisms idling.
KEEP = int(os.environ.get("KEEP", 6))
STAB = float(os.environ.get("STAB", 0.7))


def run_locomo(budgets):
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    rows = {b: {"rec": [], "chars": [], "resel": 0, "n": 0} for b in budgets}

    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        turns, qa = c["turns"], c["qa"]
        for b in budgets:
            mem = Memory(budget=b, stability=STAB)
            for t in turns:
                # LoCoMo alternates speakers; the first is treated as the user
                role = "user" if t["speaker"] == turns[0]["speaker"] else "assistant"
                mem.append(role, t["text"])
            mem.bounds = sorted({0} | set(cache[str(ci)]))
            for q in qa:
                r = mem.compose(q["question"])
                got = {turns[i]["id"] for i in r["included"] if i < len(turns)}
                need = set(q["evidence"])
                rows[b]["rec"].append(len(need & got) / len(need) if need else 0.0)
                rows[b]["chars"].append(r["chars"])
                rows[b]["resel"] += int(r["reselected"])
                rows[b]["n"] += 1
    return rows


def run_lme(budgets, limit):
    data = json.load((DATA / os.environ.get("LME", "lme_s.json")).open())[:limit]
    rows = {b: {"rec": [], "chars": [], "n": 0} for b in budgets}

    for q in data:
        sessions = q["haystack_sessions"]
        ids = q["haystack_session_ids"]
        gold = set(q["answer_session_ids"])
        # flatten sessions into turns, remembering which session each came from
        turns, owner, bounds = [], [], []
        for sid, sess in zip(ids, sessions):
            bounds.append(len(turns))
            for t in sess:
                turns.append(t)
                owner.append(sid)
        for b in budgets:
            mem = Memory(budget=b, stability=STAB)
            for t in turns:
                mem.append(t.get("role", "user"), t.get("content", "") or "")
            mem.bounds = sorted(set(bounds))
            r = mem.compose(q["question"])
            got = {owner[i] for i in r["included"] if i < len(owner)}
            rows[b]["rec"].append(len(gold & got) / len(gold) if gold else 0.0)
            rows[b]["chars"].append(r["chars"])
            rows[b]["n"] += 1
    return rows


def report(name, rows, haystack=None):
    print(f"\n{name}")
    print(f"{'budget':>8} {'recall':>9} {'full':>8} {'chars':>9} "
          + ("{:>10}".format("share") if haystack else ""))
    for b, a in rows.items():
        n = a["n"]
        rec = statistics.mean(a["rec"])
        full = sum(1 for r in a["rec"] if r >= 0.999) / n
        ch = statistics.mean(a["chars"])
        share = f"{ch/haystack:>9.1%}" if haystack else ""
        print(f"{b:>8,} {rec:>9.3f} {full:>7.1%} {ch:>9,.0f} {share}")


if __name__ == "__main__":
    budgets = [int(x) for x in os.environ.get("BUDGETS", "3000,6000,10000").split(",")]
    print("memory: BM25, no external sources, no embeddings")

    loco = run_locomo(budgets)
    report("LoCoMo (recall over evidence)", loco)
    print(f"  reselections: " + ", ".join(
        f"{b}: {a['resel']}/{a['n']}" for b, a in loco.items()))

    n = int(os.environ.get("N", 500))
    lme_budgets = [int(x) for x in
                   os.environ.get("LME_BUDGETS", "20000,60000,190000").split(",")]
    lme = run_lme(lme_budgets, n)
    hay = 495_000
    report(f"LongMemEval_s, {n} questions (recall over answer_session_ids)",
           lme, haystack=hay)
    print("\n  for comparison: BM25 top-15 gave 0.963 at 186,939 chars (37.8 %)")
    print("  Supermemory's claim: 95 % at ~720 tokens (~2,900 chars, 0.6 %)")

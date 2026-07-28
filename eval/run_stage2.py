"""
Two cheap changes, and whether they do what was claimed for them.

Stemming was measured once, in passing, at +0.014 evidence recall on LoCoMo,
and then not applied. It is applied now, so the number is re-measured against
the same corpus rather than carried forward on trust — a suffix stripper that
merges the wrong words costs recall as easily as it gains it.

Incremental indexing has no accuracy claim at all: it must leave every score
untouched. What it changes is how much work an append causes. The old rule
rebuilt the index whenever the turn count moved, from a fresh BM25 that
discarded any cached encoding; the new one rebuilds when the units change and
re-encodes only the ones that did. With BM25 the saving is negligible and the
point is elsewhere: the same hook is the difference between an embedding
retriever costing one pass over the history and costing one per turn.

So the two are checked differently — stemming by recall, indexing by counting
encodings and by insisting recall does not move.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo

from yait_byheart.memory import BM25, Memory


class Counting(BM25):
    """A BM25 that says how much encoding it was asked to do."""

    tally: dict = {}

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.tally.setdefault("encoded", 0)
        self.tally.setdefault("fits", 0)

    def _tokens(self, text):
        Counting.tally["encoded"] += 1
        return super()._tokens(text)

    def fit(self, docs):
        Counting.tally["fits"] += 1
        return super().fit(docs)


class OldMemory(Memory):
    """
    The memory as it indexed before this change, for the control.

    Reproducing it needs both halves: the trigger was the turn count, so every
    append invalidated, and the retriever was constructed fresh on each rebuild,
    so nothing could be carried over even in principle. Restoring only the
    trigger would leave the text cache intact and understate the difference —
    which is exactly what the first version of this bench did, and why it
    reported a saving of 1.0x.
    """

    def _rank(self, units, query):
        if getattr(self, "_at", None) != len(self.turns):
            self._ranker = Counting().fit([u["text"] for u in units])
            self._at = len(self.turns)
        return self._ranker.rank(query)


def recall(stem, budgets=(3000, 6000, 10000)):
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    out = {b: [] for b in budgets}
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        turns, qa = c["turns"], c["qa"]
        for b in budgets:
            mem = Memory(budget=b, stability=0.7,
                         retriever=BM25(stem=stem))
            for t in turns:
                mem.append("user" if t["speaker"] == turns[0]["speaker"]
                           else "assistant", t["text"])
            mem.bounds = sorted({0} | set(cache[str(ci)]))
            for q in qa:
                r = mem.compose(q["question"])
                got = {turns[i]["id"] for i in r["included"] if i < len(turns)}
                need = set(q["evidence"])
                out[b].append(len(need & got) / len(need) if need else 0.0)
    return {b: statistics.mean(v) for b, v in out.items()}


def indexing_work():
    """How many document encodings a conversation costs, turn by turn."""
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    ci = sorted(int(k) for k in cache)[0]
    turns, bounds = convs[ci]["turns"], sorted({0} | set(cache[str(ci)]))

    results, ranks = {}, {}
    for label, cls in (("incremental", Memory), ("as it was", OldMemory)):
        Counting.tally = {"encoded": 0, "fits": 0}
        mem = cls(budget=3000, stability=0.0, retriever=Counting())
        for i, t in enumerate(turns):
            mem.append("user" if t["speaker"] == turns[0]["speaker"]
                       else "assistant", t["text"])
            mem.bounds = sorted(b for b in bounds if b <= i) or [0]
            if i > 10:
                r = mem.compose("what did we decide")
                if i == len(turns) - 1:
                    ranks[label] = r["included"]
        results[label] = dict(Counting.tally)
    return len(turns), results, ranks


if __name__ == "__main__":
    t0 = time.monotonic()

    print("2.1 STEMMING — evidence recall on LoCoMo")
    off, on = recall(False), recall(True)
    print(f"{'budget':>8} {'no stemming':>15} {'stemming':>15} {'delta':>9}")
    for b in off:
        print(f"{b:>8,} {off[b]:>15.4f} {on[b]:>15.4f} {on[b]-off[b]:>+9.4f}")
    print(f"{'average':>8} {statistics.mean(off.values()):>15.4f} "
          f"{statistics.mean(on.values()):>15.4f} "
          f"{statistics.mean(on.values())-statistics.mean(off.values()):>+9.4f}")
    print("  measured in isolation earlier: 0.8444 → 0.8581 (+0.0137)")

    print("\n2.2 INCREMENTAL INDEX — work per conversation")
    n, res, ranks = indexing_work()
    print(f"  a {n}-turn conversation, compose on every turn")
    print(f"{'mode':<18} {'refits':>13} {'encodings':>13}")
    for label, t in res.items():
        print(f"{label:<18} {t['fits']:>13,} {t['encoded']:>13,}")
    a, b = res["incremental"]["encoded"], res["as it was"]["encoded"]
    print(f"  encoding savings: {b/a:.0f}x  ({b:,} → {a:,})")
    print("  for BM25 this is fractions of a second; for embeddings it is the cost of a run")
    same = ranks.get("incremental") == ranks.get("as it was")
    print(f"  selection unchanged: {same}   (must be True — this is only "
          f"about the amount of work)")

    print(f"\ntime: {time.monotonic()-t0:.0f} s")

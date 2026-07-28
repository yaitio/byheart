"""
Score whatever a J-score run reached before it stopped.

Written after an interrupted run lost 1400 verdicts that existed only in the
process's memory. A partial result is worth reading — at a thousand judged
questions the interval is already narrow enough to answer the question the run
was asked — but only if it says how partial it is, because a subset that
stopped mid-way is not a random sample of the whole and its category mix will
be off in whatever direction the scheduler happened to go.

    python3 eval/read_trace.py [/tmp/jscore_full.jsonl]
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

# proportions of the full LoCoMo scored set, to reweight a partial sample
FULL = {"multi-hop": 282, "temporal": 321, "open-domain": 92, "single-hop": 841}
TOTAL = sum(FULL.values())


def main(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if not rows:
        raise SystemExit(f"{path}: empty")

    by = {}
    lost = 0
    for r in rows:
        if r["ok"] is None:
            lost += 1
            continue
        by.setdefault(r["prompt"], {}).setdefault(r["cat"], []).append(r["ok"])

    print(f"read {len(rows)} verdicts of {TOTAL*2} "
          f"({len(rows)/(TOTAL*2):.0%} of the full run), unscored {lost}")

    for name, cats in by.items():
        print(f"\n{name}")
        print(f"{'category':<14} {'right':>7} {'n':>6} {'corpus share':>13}")
        for cat in sorted(cats):
            v = cats[cat]
            print(f"{cat:<14} {statistics.mean(v):>7.1%} {len(v):>6} "
                  f"{FULL.get(cat, 0)/TOTAL:>13.1%}")
        flat = [x for v in cats.values() for x in v]
        raw = statistics.mean(flat)
        # reweight, so a mix skewed by where the run stopped does not read as
        # a result about the corpus
        seen = {c: cats[c] for c in cats if c in FULL}
        w = sum(FULL[c] for c in seen) or 1
        proj = sum(statistics.mean(seen[c]) * FULL[c] for c in seen) / w
        se = math.sqrt(raw * (1 - raw) / len(flat))
        print(f"{'as measured':<14} {raw:>7.1%} {len(flat):>6}")
        print(f"{'reweighted':<14} {proj:>7.1%}   ±{se*100:.1f} pp, "
              f"95 % {(proj-1.96*se)*100:.1f}..{(proj+1.96*se)*100:.1f}")
        if len(seen) < len(FULL):
            print(f"  warning: categories are missing — "
                  f"{sorted(set(FULL) - set(seen))}")
    print("\nMem0's published LoCoMo claim: 92.5")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/jscore_full.jsonl")

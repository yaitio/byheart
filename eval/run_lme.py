"""
Step 3 — LongMemEval_s, against a published claim.

Supermemory reports 95 % Recall@15 on this set "while adding only ~720 tokens".
Both halves are checkable here without a judge: LongMemEval annotates every
question with `answer_session_ids`, so recall is a set intersection, and the
size of what a strategy returns is just a character count.

Each question carries its own haystack of ~53 sessions and ~120 k tokens, so
this is an order of magnitude past LoCoMo and squarely in the regime the whole
folding idea was proposed for.

Sessions are used as the retrieval unit because the benchmark defines its
ground truth at session level and because they are free — no segmentation call
is needed to obtain them. That keeps this run honest about cost: any LLM
segmentation on top has to earn its place against a structure the data already
provides.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / os.environ.get("FILE","lme_s.json")
_W = re.compile(r"\w+")


class BM25:
    K1, B = 1.5, 0.75

    def __init__(self, docs):
        self.docs = [_W.findall(d.lower()) for d in docs]
        self.n = len(self.docs) or 1
        self.avg = sum(len(d) for d in self.docs) / self.n
        self.tf, df = [], {}
        for d in self.docs:
            c = {}
            for w in d:
                c[w] = c.get(w, 0) + 1
            self.tf.append(c)
            for w in c:
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for w, c in df.items()}

    def rank(self, query):
        q = _W.findall(query.lower())
        sc = []
        for i, d in enumerate(self.docs):
            dl, s = len(d), 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f:
                    s += self.idf.get(w, 0.0) * f * (self.K1 + 1) / (
                        f + self.K1 * (1 - self.B + self.B * dl / (self.avg or 1)))
            sc.append(s)
        return sorted(range(len(self.docs)), key=lambda i: -sc[i])


def session_text(sess, date=""):
    return f"[{date}]\n" + "\n".join(
        f'{t.get("role","")}: {t.get("content","")}' for t in sess)


def main():
    limit = int(os.environ.get("N", 500))
    data = json.load(DATA.open())[:limit]
    print(f"{DATA.name}: {len(data)} questions")

    ks = (5, 10, 15, 30)
    hits = {k: [] for k in ks}
    chars = {k: [] for k in ks}
    by_type = {}
    sizes = []

    for q in data:
        sessions = q["haystack_sessions"]
        ids = q["haystack_session_ids"]
        dates = q.get("haystack_dates") or [""] * len(sessions)
        gold = set(q["answer_session_ids"])
        texts = [session_text(s, d) for s, d in zip(sessions, dates)]
        sizes.append(sum(len(t) for t in texts))

        order = BM25(texts).rank(q["question"])
        for k in ks:
            top = {ids[i] for i in order[:k]}
            r = len(gold & top) / len(gold) if gold else 0.0
            hits[k].append(r)
            chars[k].append(sum(len(texts[i]) for i in order[:k]))
            if k == 15:
                by_type.setdefault(q.get("question_type", "?"), []).append(r)

    print(f"haystack: {statistics.mean(sizes):,.0f} chars on average "
          f"(~{statistics.mean(sizes)/4:,.0f} tokens)\n")
    print(f"{'Recall@K':>9} {'recall':>9} {'full':>8} {'chars':>10} {'haystack share':>14}")
    for k in ks:
        rec = statistics.mean(hits[k])
        full = sum(1 for r in hits[k] if r >= 0.999) / len(hits[k])
        ch = statistics.mean(chars[k])
        print(f"{'@'+str(k):>9} {rec:>9.3f} {full:>7.1%} {ch:>10,.0f} "
              f"{ch/statistics.mean(sizes):>13.1%}")

    print(f"\nRecall@15 by question type:")
    for t, v in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"  {t:<28} {statistics.mean(v):>6.3f}  (n={len(v)})")

    print(f"\nSupermemory's claim: 95 % Recall@15 at ~720 added tokens")


if __name__ == "__main__":
    main()

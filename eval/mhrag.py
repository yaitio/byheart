"""
MultiHop-RAG as an external knowledge base beside a LoCoMo conversation.

The question this exists to answer is whether one memory can hold two sources
at once — a conversation and a corpus that has nothing to do with it — and keep
them straight: answer from the conversation when the answer is there, reach
into the corpus when it is not, and stay quiet when neither has it.

Chunking, because a whole article cannot be the unit. The corpus is news, with
a median article of 7 800 characters; a single one would take three quarters of
a 10 000-character budget, and these questions need two to four articles to
answer. Articles are cut on blank lines into passages of roughly a segment's
size, which is the same unit the conversation side uses — comparing pools
scored in one index only means anything if the pools are made of similar
things.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
TARGET = 1200          # characters per passage, close to a dialogue segment


def chunk(body: str, title: str, target: int = TARGET) -> list:
    """Cut an article into passages, keeping the title on each."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > target:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    return [f"{title}\n{c}" for c in out]


def load_corpus(limit: int | None = None) -> list:
    docs = json.load((DATA / "mhrag_corpus.json").open())[:limit]
    return [{"text": c, "source": d.get("source", "news"),
             "title": d.get("title", "")}
            for d in docs for c in chunk(d.get("body", ""), d.get("title", ""))]


def load_queries() -> dict:
    qs = json.load((DATA / "mhrag_queries.json").open())
    by: dict = {}
    for q in qs:
        by.setdefault(q.get("question_type"), []).append(q)
    return by


class Source:
    """
    An external source over a fixed pool, returning candidates for a query.

    It returns candidates and no scores. Scoring is the memory's job, because
    the decision to include is a comparison against what the conversation
    found, and a comparison is only valid when one index produced both sides.
    A source that scored its own material would be handing over numbers from a
    different idf table and the comparison would quietly stop meaning anything.
    """

    def __init__(self, pool: list, k: int = 16) -> None:
        # Generous, because the memory bounds the block by budget and the
        # comparison decides what survives. Six was chosen when the block had
        # no bound at all and the source had to be the limit; with the bound in
        # place, returning too few is the only mistake that cannot be undone
        # downstream — a candidate never offered can never be included.
        from yait_byheart.memory import BM25
        self.pool = pool
        self.k = k
        self.index = BM25().fit([p["text"] for p in pool])

    def __call__(self, query: str) -> list:
        order = self.index.rank(query)[:self.k]
        return [self.pool[i] for i in order]

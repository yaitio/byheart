"""
yait-memory
===========

Memory for long conversations, in four rules and no infrastructure.

    from yait_byheart import Memory

    mem = Memory(budget=20_000)
    mem.append("user", "we decided on 55 a month", when="8 May, 2023")
    msgs = mem.compose("what did we decide about pricing?")["messages"]

``compose`` returns messages in the universal format, so it drops into any
framework and requires none. Retrieval is BM25 in-process: no server, no vector
store, and no model call when a turn is added.

The four rules, each measured on its own in ``FINDINGS.md``:

1. below a token budget, send the history as it is;
2. above it, assemble the last N turns plus the best M topic segments — a
   segment beats an utterance as the retrieval unit, 0.844 against 0.723;
3. keep that selection still, so the provider's cache holds — worth 84 % of
   the bill, and more than every retrieval improvement measured here put
   together;
4. outside knowledge arrives as an ordinary message at the end, and only when
   it beats what the conversation itself turned up.

A corpus to put behind rule 4 ships alongside, with the same commitments — no
dependency, no server:

    from yait_byheart import Memory, Knowledge

    docs = Knowledge("handbook.db")          # SQLite FTS5, one file
    docs.add({"text": chunk, "source": ...} for chunk in chunks)
    mem = Memory(budget=20_000, external=docs)

``Knowledge("memory")`` keeps it in process instead, and any store implementing
``add`` / ``search`` / ``__iter__`` is accepted in the same place — which is
also how a corpus moves between them: ``dst.add(src)``, in either direction.

``retriever`` takes anything with ``fit(docs)`` and ``rank(query)``, so a dense
retriever can be injected. None ships here. One was written and measured:
cosine alone scored 0.745 evidence recall against BM25's 0.832, and fusing the
two helped only where a question shared little vocabulary with its answer
(+0.037, 3.2 sigma) while hurting where it shared a lot (-0.026, -2.6 sigma),
netting zero. It was removed after that measurement.

The one case it would be needed for is the one nothing here has measured: a
corpus in more than one language, where lexical matching is not weak but
impossible — the Russian word for "memory" shares not one character with it.
"""

__version__ = "0.1.1"

from ._time import resolve as resolve_time                        # noqa: F401
from .knowledge import Knowledge, doc_id                          # noqa: F401
from .memory import BM25, DERIVED, SAID, SUPPLIED, Memory         # noqa: F401

__all__ = ["Memory", "Knowledge", "BM25", "resolve_time", "doc_id",
           "SAID", "SUPPLIED", "DERIVED"]

"""
A corpus and its structure, read together.

``Knowledge`` finds the passage that answers a question. It cannot find one
whose answer is not in any passage, and there are two such kinds: an answer
split across documents that do not mention each other, and an answer that is a
property of the whole set. A ``Graph`` knows those connections. This reads
both.

    from yait_byheart import Corpus, Knowledge, Graph, Memory

    corpus = Corpus(Knowledge("rfc.db"), Graph("rfc.graph.jsonl"))
    mem = Memory(budget=20_000, external=corpus)

It is callable and returns ``{"text", "source"}``, exactly what a bare
``Knowledge`` returns, so it drops into ``external=`` in its place and nothing
downstream changes.

**Source passages, never a verbalisation of the graph.** A walk could easily
answer with a sentence assembled from edges, and it would be shorter and read
better — and it would also break the memory's admission test, which compares
candidates against ~900-character conversation segments and was calibrated on
material of that shape. A forty-character synthetic phrase is a different
distributional animal. So the graph is used to decide *which* passages, and
the passages are what comes back.

**No model is called, at any point.** The graph is walked with dictionaries and
the passages are fetched by locator. That is what keeps a corpus a file you can
copy rather than a service, and it is enforced by a test rather than promised.
"""

from __future__ import annotations

from typing import Any

__all__ = ["Corpus"]


class Corpus:
    """
    Passages, plus the connections between the documents holding them.

    ``hops`` is how far a walk goes from an entity the question named. One
    reaches what a document points at; two reaches what *that* points at, which
    is where a genuinely multi-document answer lives and also where the noise
    starts. The default is one, and the second hop is worth turning on only
    where a measurement says so.
    """

    def __init__(self, knowledge, graph=None, *, k: int = 10, hops: int = 1,
                 relations: "tuple[str, ...] | None" = None) -> None:
        self.knowledge = knowledge
        self.graph = graph
        self.k = k
        self.hops = hops
        # Which edges a walk may follow. A citation is a "see also" and an
        # Obsoletes: is an assertion; letting the first stand in for the second
        # answers "what replaced this" with whatever the document happened to
        # mention. None means all of them.
        self.relations = tuple(relations) if relations else None

    # ── reading ──────────────────────────────────────────────────────────
    def search(self, query: str, k: "int | None" = None) -> "list[dict]":
        k = self.k if k is None else k
        found = self.knowledge.search(query, k=k)
        if self.graph is None:
            return found

        seen = {d.get("source") for d in found}
        extra = [d for d in self._through_graph(query, k)
                 if d.get("source") not in seen]

        # Lexical hits first, then what the walk added. Not a ranking — the
        # memory rescores every candidate against the conversation in a single
        # index, and a score from here would be read as a judgement it is not
        # entitled to make. What this decides is the *set*.
        return (found + extra)[:k * 2]

    def _through_graph(self, query: str, k: int) -> "list[dict]":
        """
        Use the walk to choose *where* to look, then look there.

        The obvious version — collect the ``src`` of every edge reached — was
        tried and is wrong, in a way worth writing down. A citation edge's
        locator points at the place the citation was *written*, which is
        almost always a references or IANA section. So the walk arrived at
        exactly the right documents and handed back their bibliographies:
        asked what replaced RFC 1766 and what it says about Content-Language,
        it reached RFC 3282 and returned "§7 References".

        A reached entity is therefore read as a **scope**, not as a list of
        passages. Everything the corpus holds under that entity becomes the
        pool, and the question decides which of it matters. Edge locators are
        still added, because on an asserted edge they do point at the claim.
        """
        entities = self.graph.mentions(query)
        if not entities:
            return []

        reached: "set[str]" = set()
        locators: "set[str]" = set()
        for entity in entities:
            for edge in self._walk(entity):
                reached.add(edge["s"])
                reached.add(edge["o"])
                if edge.get("src"):
                    locators.add(edge["src"])
        if not reached:
            return []

        # A passage belongs to an entity when the entity names it — which is
        # what a locator is for. "RFC 9110 §15.2.1 …" belongs to "RFC 9110",
        # "book:hobsbawm#p112" to "book:hobsbawm". A store whose locators say
        # nothing about which document they came from cannot be scoped this
        # way, and falls back to the edge locators alone.
        pool = [d for d in self.knowledge
                if any(str(d.get("source", "")).startswith(e) for e in reached)
                or d.get("source") in locators]
        return _rank(pool, query, self.knowledge, k)

    def _walk(self, entity: str) -> "list[dict]":
        edges = list(self.graph.edges_of(entity))
        for _ in range(max(0, self.hops - 1)):
            reached = {e["s"] for e in edges} | {e["o"] for e in edges}
            for node in list(reached):
                edges += self.graph.edges_of(node)
        if self.relations:
            edges = [e for e in edges if e["p"] in self.relations]
        return edges

    def __call__(self, query: str) -> "list[dict]":
        return self.search(query)

    def __len__(self) -> int:
        return len(self.knowledge)

    def __iter__(self):
        return iter(self.knowledge)

    def __repr__(self) -> str:
        return (f"Corpus({self.knowledge!r}, {self.graph!r}, "
                f"hops={self.hops})")


def _rank(pool: "list[dict]", query: str, knowledge, k: int) -> "list[dict]":
    """
    Order passages the walk reached by how well they answer the question.

    Uses the same retriever the store uses, over the reached passages alone —
    scoring them inside the whole corpus would put them back in competition
    with everything the walk deliberately excluded, which is the competition
    they already lost.
    """
    if not pool:
        return []
    from .memory import BM25, _scores
    index = BM25().fit([d["text"] for d in pool])
    scores = _scores(index, query)
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    return [pool[i] for i in order[:k] if scores[i] > 0]

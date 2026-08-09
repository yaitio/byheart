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
                 relations: "tuple[str, ...] | None" = None,
                 communities: bool = False,
                 descriptors: "dict[int, str] | None" = None) -> None:
        self.knowledge = knowledge
        self.graph = graph
        self.k = k
        self.hops = hops
        # Which edges a walk may follow. A citation is a "see also" and an
        # Obsoletes: is an assertion; letting the first stand in for the second
        # answers "what replaced this" with whatever the document happened to
        # mention. None means all of them.
        self.relations = tuple(relations) if relations else None

        # A second, coarser way in, for questions no single passage answers.
        # The graph's connected components are subject areas — on the RFC
        # series they come out as DNS, LDAP, HTTP, TLS and MIME with nobody
        # naming them — and a question about how something changed across a
        # corpus is nearly always a question about one of those.
        #
        # `descriptors` is the hook for community summaries someone paid a
        # model to write. It is not needed for the routing (see
        # `_through_communities`), and whatever routes, what comes back is
        # always source passages: a synthesised answer scores zero on evidence
        # recall and breaks the memory's admission test besides.
        self.communities = communities
        self._descriptors = descriptors
        self._groups: "list[set[str]] | None" = None
        self._desc_index = None

    # ── reading ──────────────────────────────────────────────────────────
    def search(self, query: str, k: "int | None" = None) -> "list[dict]":
        k = self.k if k is None else k
        found = self.knowledge.search(query, k=k)
        if self.graph is None:
            return found

        seen = {d.get("source") for d in found}
        extra = [d for d in self._through_graph(query, k)
                 if d.get("source") not in seen]
        if self.communities:
            seen |= {d.get("source") for d in extra}
            extra += [d for d in self._through_communities(query, k, found)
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

    # ── the coarse way in ────────────────────────────────────────────────
    def _build_communities(self) -> None:
        """
        One descriptor per community, and the passages under each.

        The descriptor index is built only for callers who supply summaries;
        the routing that actually works needs none — see
        `_through_communities`. Titles are kept as its default so a supplied
        descriptor and a free one are ranked the same way.
        """
        from .memory import BM25
        self._groups = self.graph.communities(relations=self.relations)
        self._members: "list[list[dict]]" = []
        texts = []
        for i, group in enumerate(self._groups):
            docs = [d for d in self.knowledge
                    if any(str(d.get("source", "")).startswith(e) for e in group)]
            self._members.append(docs)
            if self._descriptors and i in self._descriptors:
                texts.append(self._descriptors[i])
            else:
                # Titles only — the body would drown the subject in prose and
                # make every community match every question.
                titles = {str(d.get("source", "")).split("§", 1)[-1] for d in docs}
                texts.append(" ".join(sorted(titles)))
        self._desc_index = BM25().fit(texts)

    def _through_communities(self, query: str, k: int,
                             anchors: "list[dict] | None" = None) -> "list[dict]":
        """
        Widen from where the question already landed.

        Matching a question against a community *descriptor* was tried and is
        a bad router: a descriptor made of every section title a community
        carries runs to thousands of words, any specific match dissolves in
        it, and a small unrelated community wins on a coincidence. Measured —
        a question about HTTP 3xx status codes selected WebDAV, one about the
        renaming of 413 selected NTP, one about replay attacks selected IPsec.

        The fine level is the better router. The passages plain retrieval
        already found say which subject area the question is in, and the
        community those passages sit in is the one to widen into. It needs no
        descriptor, no model and no parameter, and it cannot pick a community
        that has nothing to do with the question, because the evidence for the
        choice is a passage that matched.
        """
        if self.graph is None:
            return []
        if self._groups is None:
            self._build_communities()
        anchors = anchors or self.knowledge.search(query, k=k)
        if not anchors:
            return []

        votes: "dict[int, int]" = {}
        for doc in anchors:
            src = str(doc.get("source", ""))
            for i, group in enumerate(self._groups):
                if any(src.startswith(e) for e in group):
                    votes[i] = votes.get(i, 0) + 1
                    break
        if not votes:
            return []
        best = max(votes, key=votes.get)
        return _rank(self._members[best], query, self.knowledge, k)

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

    **The walk decides who is eligible; the corpus decides how they rank.**
    This function used to fit a fresh index over the reached passages alone,
    reasoning that scoring them inside the whole corpus would put them back in
    a competition they had already lost. That confuses *position* with
    *weight*. A walk gathers a topically coherent neighbourhood, so inside it
    the topic's own words appear nearly everywhere and their idf collapses —
    which is to say the words the question is actually about stop
    discriminating, exactly where they matter.

    Measured on 300 RFCs: the walk narrows 24 797 passages to 208 and 99 % of
    the annotated evidence is inside them, yet ranking within that pool
    returned 0.426 where the same candidates ranked on corpus-wide statistics
    returned 0.515. Eight points and a wrong conclusion about graphs, from one
    line.

    The store is asked for a generous ranking and the walk's passages are read
    off it in that order. If none of them surface — the pool sits below the
    store's horizon — the old local ranking is the fallback, since a local
    order beats no order.
    """
    if not pool:
        return []
    from .memory import BM25, _scores

    want = {d.get("source") for d in pool}
    by_source = {d.get("source"): d for d in pool}
    ranked = [by_source[d["source"]]
              for d in knowledge.search(query, k=max(k * 50, 200))
              if d.get("source") in want]
    if ranked:
        return ranked[:k]

    index = BM25().fit([d["text"] for d in pool])
    scores = _scores(index, query)
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    return [pool[i] for i in order[:k] if scores[i] > 0]

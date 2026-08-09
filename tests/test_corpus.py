"""
Tests for reading a corpus together with its structure.

The two mistakes this exists to prevent, both found by measuring rather than
by reasoning:

  * **an edge locator is not the answer's location.** A citation edge points
    at where the citation was *written*, which is a references section. The
    walk arrived at the right documents and handed back their bibliographies.
  * **a citation is not an assertion.** Following both doubled the document
    scope and halved what was solved: asked what replaced a document, the
    walk answered with whatever that document happened to mention.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart import Corpus, Graph, Knowledge, Memory

PASSAGES = [
    {"text": "The Foo header carries a token and must not be cached.",
     "source": "DOC 1 §2 The Foo header"},
    {"text": "References: DOC 1, DOC 9.", "source": "DOC 2 §7 References"},
    {"text": "The Foo header now carries a list and may be cached.",
     "source": "DOC 2 §3 The Foo header"},
    {"text": "Unrelated matter about tariffs and shipping lanes.",
     "source": "DOC 9 §1 Trade"},
]

EDGES = [
    {"s": "DOC 2", "p": "obsoletes", "o": "DOC 1", "src": "DOC 2 §front"},
    # A citation *out of* DOC 1, so one hop can reach it and the difference
    # between following assertions and following mentions is visible here
    # rather than needing a second hop to appear.
    {"s": "DOC 1", "p": "cites", "o": "DOC 9", "src": "DOC 2 §7 References"},
]


@pytest.fixture
def parts():
    with tempfile.TemporaryDirectory() as d:
        k = Knowledge(Path(d) / "k.db")
        k.add(PASSAGES)
        g = Graph(Path(d) / "g.jsonl")
        g.add(EDGES)
        yield k, g


# ── the seam ─────────────────────────────────────────────────────────────────

def test_without_a_graph_it_is_the_store(parts):
    k, _ = parts
    c = Corpus(k)
    assert [d["source"] for d in c.search("tariffs")] == \
           [d["source"] for d in k.search("tariffs")]


def test_it_is_callable_like_a_store(parts):
    k, g = parts
    c = Corpus(k, g)
    assert c("Foo header") == c.search("Foo header")


def test_it_plugs_into_memory_in_place_of_a_store(parts):
    k, g = parts
    mem = Memory(budget=200, external=Corpus(k, g))
    mem.append("user", "I was reading the specification the other evening")
    mem.append("assistant", "which part of it?")
    out = mem.compose("what does DOC 1 say about the Foo header?")
    body = "\n".join(p["text"] for m in out["messages"] for p in m["parts"])
    assert "Foo header" in body


# ── what the walk is for ─────────────────────────────────────────────────────

def test_the_graph_reaches_a_document_the_question_never_names(parts):
    k, g = parts
    # The question names DOC 1 only, and nothing in DOC 1 says DOC 2 exists —
    # the successor is the one that declares the relation, so the walk has to
    # read it backwards to get there.
    #
    # This pins the mechanism, not a win over plain retrieval: on four
    # passages BM25 finds everything, and whether the walk *helps* is a
    # question for a real corpus. eval/run_phase0.py answers that one.
    query = "DOC 1 has a section on the Foo header; what does its replacement say?"
    c = Corpus(k, g, relations=("obsoletes",))
    assert g.mentions(query) == {"DOC 1"}
    reached = {e["s"] for e in c._walk("DOC 1")} | {e["o"] for e in c._walk("DOC 1")}
    assert "DOC 2" in reached
    assert "DOC 2 §3 The Foo header" in [d["source"] for d in c.search(query, k=3)]


def test_a_citation_is_not_an_assertion(parts):
    k, g = parts
    reach = lambda rels: (
        lambda c: {e["s"] for e in c._walk("DOC 1")} | {e["o"] for e in c._walk("DOC 1")}
    )(Corpus(k, g, relations=rels))

    # Following mentions as well as assertions widens what the walk considers.
    assert reach(None) == {"DOC 1", "DOC 2", "DOC 9"}
    assert reach(("obsoletes",)) == {"DOC 1", "DOC 2"}

    # Only the scope is pinned here. On four passages the extra document is
    # dropped anyway — it shares no word with the question and scores zero —
    # so the *harm* is a scale effect and does not reproduce at this size.
    # Measured where it does: on 300 documents, following citations took the
    # average scope from 4.2 documents to 20.9 and halved what was solved,
    # from 6 of 20 multihop questions to 3. See eval/run_phase0.py.


def test_an_edge_locator_alone_would_return_the_bibliography(parts):
    k, g = parts
    # The cites edge's own locator is a references section. Reading edge
    # locators as the answer's location is what returned bibliographies.
    assert EDGES[1]["src"] == "DOC 2 §7 References"
    got = [d["source"] for d in
           Corpus(k, g, relations=("obsoletes",)).search(
               "DOC 1 Foo header replacement", k=3)]
    assert "DOC 2 §3 The Foo header" in got


def test_passages_come_back_not_a_summary_of_edges(parts):
    k, g = parts
    for d in Corpus(k, g).search("Foo header", k=5):
        assert d["text"] in [p["text"] for p in PASSAGES]


def test_the_class_the_graph_is_not_for_is_left_alone(parts):
    k, g = parts
    plain = [d["source"] for d in k.search("tariffs and shipping", k=3)]
    linked = [d["source"] for d in Corpus(k, g).search("tariffs and shipping", k=3)]
    assert plain[0] == linked[0]


# ── no model, ever ───────────────────────────────────────────────────────────

def test_reading_makes_no_model_call(parts, monkeypatch):
    """
    The invariant the whole design is sold on, enforced rather than promised.

    Anything reaching for a network client would raise here, so a future
    change that quietly adds one fails this test instead of a cost report
    three weeks later.
    """
    import socket

    def refuse(*a, **kw):
        raise AssertionError("the read path opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    k, g = parts
    c = Corpus(k, g, relations=("obsoletes",))
    assert c.search("DOC 1 Foo header replacement", k=5)
    assert c("what replaced DOC 1?") is not None


# ── widening into the subject area (phase 4) ─────────────────────────────────

def test_communities_are_the_graphs_own_components(parts):
    k, g = parts
    # DOC 1 and DOC 2 are joined by an obsoletes edge; DOC 9 only by a
    # citation, so it is its own subject area under the asserted relations.
    groups = g.communities(relations=("obsoletes",))
    assert {"DOC 1", "DOC 2"} in groups
    assert all("DOC 9" not in grp for grp in groups)


def test_citations_would_merge_every_community_into_one(parts):
    k, g = parts
    assert len(g.communities(relations=None)) == 1


def test_widening_is_anchored_on_what_retrieval_already_found(parts):
    """
    The router is the fine level, not a descriptor.

    Matching a question against a community descriptor was tried and is a bad
    router: a descriptor made of every section title runs to thousands of
    words and a small unrelated community wins on a coincidence. Measured on
    the real corpus, a question about HTTP 3xx status codes selected WebDAV,
    the renaming of 413 selected NTP, and replay attacks selected IPsec.
    Anchoring on the passages plain retrieval already found cannot do that:
    the evidence for the choice is a passage that matched.
    """
    k, g = parts
    c = Corpus(k, g, relations=("obsoletes",), communities=True)
    anchors = [{"source": "DOC 1 §2 The Foo header"}]
    got = [d["source"] for d in c._through_communities("Foo header", 5, anchors)]
    assert any(s.startswith("DOC 2") for s in got)     # widened to the successor
    assert not any(s.startswith("DOC 9") for s in got)  # not into a stranger


def test_nothing_to_anchor_on_means_no_widening(parts):
    # An empty anchor list means "find them yourself"; a query that matches
    # nothing is what genuinely leaves the router with no evidence, and it
    # must then widen into nothing rather than into an arbitrary community.
    k, g = parts
    c = Corpus(k, g, relations=("obsoletes",), communities=True)
    assert k.search("zzzz qqqq wwww") == []
    assert c._through_communities("zzzz qqqq wwww", 5) == []


def test_widening_still_returns_passages(parts):
    k, g = parts
    c = Corpus(k, g, relations=("obsoletes",), communities=True)
    for d in c.search("Foo header", k=5):
        assert d["text"] in [p["text"] for p in PASSAGES]


# ── the search path at a size the other tests never reach ────────────────────

def _word(i: int, prefix: str) -> str:
    """A letter-only token, so nothing leaks between the two vocabularies."""
    out = ""
    while True:
        out = chr(ord("a") + i % 26) + out
        i //= 26
        if not i:
            return prefix + out


def _big(d: Path, docs: int = 1200):
    """
    A corpus and a graph over it, large enough for selectivity to exist.

    Everything else in this file works at a handful of passages, which is the
    scale at which a walk cannot fail to narrow. The defect this guards
    against only appears higher up: on a real 21 569-node graph the entry
    point once matched 3 350 entities and the walk reached 99 % of the
    corpus, so `Corpus.search` returned what plain lexical search already
    had, and the graph arm was indistinguishable from no graph at all.

    The two vocabularies share no token, deliberately. Two earlier attempts
    at this fixture failed because they did: passage text carrying the same
    words as the node names means lexical ranking finds the passage on its
    own, the walk adds nothing, and the test would have measured the fixture
    rather than the code. Even a digit leaks — "director-7" stems to
    `director` and `7`, and `7` matched "unit 7" in the text.
    """
    store = Knowledge(d / "big.db")
    store.add([{"text": f"the {_word(i, 'topic')} programme was reviewed",
                "source": f"p{i}"} for i in range(docs)])
    g = Graph(d / "big.jsonl")
    g.add([{"s": _word(i % 40, "chair"), "p": "oversees",
            "o": _word(i, "topic"), "src": f"p{i}"} for i in range(docs)])
    return store, g


def test_the_graph_still_adds_something_on_a_large_corpus():
    with tempfile.TemporaryDirectory() as d:
        store, g = _big(Path(d))
        c = Corpus(store, g, k=10)
        q = f"programme reviewed by {_word(7, 'chair')}"
        lexical = {x["source"] for x in store.search(q, k=10)}
        both = {x["source"] for x in c.search(q)}
        # If these are equal the graph is decorative, whatever it costs.
        assert both != lexical
        assert both >= lexical          # never *loses* a lexical hit


def test_the_walk_gets_its_own_budget_not_the_leftovers():
    with tempfile.TemporaryDirectory() as d:
        store, g = _big(Path(d))
        c = Corpus(store, g, k=10)
        got = c.search(f"programme reviewed by {_word(7, 'chair')}")
        # Lexical already fills k, so a hybrid capped at k can never show the
        # graph contributing — the harness made exactly that mistake and read
        # the resulting tie as "the graph adds nothing".
        assert 10 < len(got) <= 20


def test_the_walk_ranks_on_corpus_statistics_not_its_own_pool():
    """
    The invariant: who is eligible is the walk's decision, how they rank is the
    corpus's.

    Fitting a fresh index over the reached passages was the original design and
    it is subtly wrong: a walk gathers a topically coherent neighbourhood, so
    inside it the topic's own words appear nearly everywhere, their idf
    collapses, and the terms the question is about stop discriminating. On 300
    RFCs that cost eight points of recall — 0.426 against 0.515 on identical
    candidates — and produced a conclusion about graphs that was really a
    conclusion about one line.
    """
    with tempfile.TemporaryDirectory() as d:
        store, g = _big(Path(d))
        c = Corpus(store, g, k=10)
        q = f"programme reviewed by {_word(7, 'chair')}"

        got = [x["source"] for x in c.search(q)]
        eligible = set(got)
        # The store's own order over the same documents, taken from a ranking
        # it computed against the whole corpus.
        corpus_order = [x["source"] for x in store.search(q, k=2000)
                        if x["source"] in eligible]
        assert corpus_order, "the store ranked none of the walk's passages"
        # Every passage the walk added must appear in the store's relative
        # order, not in an order invented inside the neighbourhood.
        walked = [s for s in got if s in corpus_order]
        assert walked == [s for s in corpus_order if s in walked]

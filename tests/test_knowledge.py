"""
Tests for the corpus beside the conversation.

Two things carry most of the weight here.

**The tiers must not disagree.** An in-process list and a file are meant to be
the same store at two sizes, and the way that breaks is silent: BM25's ``rank``
orders the whole corpus, so a naive top-k hands back documents for a query
sharing no word with any of them, while FTS5 answers only with rows that
matched. Every test written against one backend would still pass.

**The seam into ``Memory`` is one call.** A store is a recall device and never
a verdict — the memory rescores every candidate against the conversation's own
segments — so these tests check that candidates *arrive*, not that they win.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart.knowledge import Knowledge, doc_id
from yait_byheart.memory import Memory

DOCS = [
    {"text": "Oslo is the capital of Norway and its largest city.", "source": "geo 1"},
    {"text": "Bergen sits on the west coast, known for rain and fish.", "source": "geo 2"},
    {"text": "The memory layer makes no model call when reading.", "source": "readme"},
]


@pytest.fixture
def tmpdb():
    with tempfile.TemporaryDirectory() as d:
        yield str(Path(d) / "k.db")


def both(tmpdb):
    """The same corpus in both shipped tiers."""
    for where in ("memory", tmpdb):
        store = Knowledge(where)
        store.add(DOCS)
        yield store


# ── the tiers agree ──────────────────────────────────────────────────────────

def test_tiers_return_the_same_hits(tmpdb):
    got = [[d["source"] for d in s.search("capital of Norway", k=1)]
           for s in both(tmpdb)]
    assert got[0] == got[1] == ["geo 1"]


def test_no_match_means_no_results_in_both(tmpdb):
    # The divergence this exists to prevent: `rank` orders every document, so
    # a top-k slice would return three answers to a query about nothing.
    for store in both(tmpdb):
        assert store.search("zzzz qqqq wwww") == []


def test_a_query_carrying_fts_operators_does_not_crash(tmpdb):
    # "AND", "-", "*" and quotes are query *language* to FTS5. A search that
    # raises on the word "and" is not a search.
    for store in both(tmpdb):
        for query in ('rain AND fish', 'what is -this?', 'NEAR("a" "b")',
                      'fish*', 'say "hello"'):
            assert isinstance(store.search(query), list)


def test_both_tiers_cap_at_k(tmpdb):
    for store in both(tmpdb):
        assert len(store.search("the", k=1)) <= 1


# ── identity and upsert ──────────────────────────────────────────────────────

def test_id_is_a_function_of_content(tmpdb):
    assert doc_id("a", "s") == doc_id("a", "s")
    assert doc_id("a", "s") != doc_id("a", "t")


def test_adding_twice_does_not_duplicate(tmpdb):
    # A migration that fails half-way is retried, and without a stable id the
    # retry appends a second copy of everything it already moved.
    for store in both(tmpdb):
        before = len(store)
        store.add(DOCS)
        assert len(store) == before == 3


def test_metadata_updates_in_place(tmpdb):
    for store in both(tmpdb):
        store.add([{**DOCS[0], "page": 7}])
        assert len(store) == 3
        hit = store.search("capital of Norway", k=1)[0]
        assert hit["page"] == 7


def test_a_document_without_text_is_refused(tmpdb):
    for store in both(tmpdb):
        with pytest.raises(ValueError):
            store.add([{"text": "   ", "source": "x"}])


def test_a_bare_string_is_a_document(tmpdb):
    for store in both(tmpdb):
        store.add(["a plain string counts as one document"])
        assert len(store) == 4


def test_delete(tmpdb):
    for store in both(tmpdb):
        ids = [d["id"] for d in store if d["source"] == "geo 2"]
        store.delete(ids)
        assert len(store) == 2
        # No stopword list, so "rain AND fish" would still match the Oslo
        # sentence on the word "and" — idf makes it worthless for ranking but
        # it is still a match, in both tiers. The query here shares nothing.
        assert store.search("rain fish") == []


# ── migration ────────────────────────────────────────────────────────────────

def test_a_store_copies_into_another_in_one_call(tmpdb):
    src = Knowledge(tmpdb)
    src.add(DOCS)
    dst = Knowledge("memory")
    dst.add(src)                                  # the whole migration story
    assert len(dst) == len(src) == 3
    assert dst.search("capital", k=1)[0]["source"] == "geo 1"


def test_migration_survives_a_round_trip(tmpdb):
    up = Knowledge("memory")
    up.add(DOCS)
    down = Knowledge(tmpdb)
    down.add(up)
    again = Knowledge("memory")
    again.add(down)
    assert {d["id"] for d in again} == {d["id"] for d in up}


def test_add_consumes_a_generator_lazily(tmpdb):
    seen = []

    def stream():
        for d in DOCS:
            seen.append(d["source"])
            yield d

    store = Knowledge(tmpdb)
    assert store.add(stream(), batch=1) == 3
    assert seen == ["geo 1", "geo 2", "readme"]


def test_iteration_keeps_insertion_order(tmpdb):
    store = Knowledge(tmpdb)
    store.add(DOCS)
    assert [d["source"] for d in store] == ["geo 1", "geo 2", "readme"]


# ── the seam into Memory ─────────────────────────────────────────────────────

def test_a_store_plugs_into_memory_unchanged(tmpdb):
    store = Knowledge(tmpdb)
    store.add(DOCS)
    mem = Memory(budget=200, external=store)
    mem.append("user", "I have been reading about Scandinavian cities lately")
    mem.append("assistant", "which ones caught your attention?")

    out = mem.compose("which city is the capital of Norway?")
    body = "\n".join(p["text"] for m in out["messages"] for p in m["parts"])
    assert "Oslo" in body


def test_the_memory_still_rejects_material_it_beats(tmpdb):
    # A store hands back candidates, never a verdict: the memory admits them
    # only when they beat what the conversation itself turned up.
    store = Knowledge(tmpdb)
    store.add([{"text": "Sorting algorithms compare and swap elements.",
                "source": "cs"}])
    mem = Memory(budget=200, external=store)
    for _ in range(6):
        mem.append("user", "we agreed the price would be 55 a month from May")
        mem.append("assistant", "noted, 55 a month from May")

    out = mem.compose("what did we agree about the price?")
    body = "\n".join(p["text"] for m in out["messages"] for p in m["parts"])
    assert "Sorting algorithms" not in body


# ── refusals ─────────────────────────────────────────────────────────────────

def test_an_unknown_scheme_says_what_to_do(tmpdb):
    with pytest.raises(NotImplementedError) as exc:
        Knowledge("qdrant://host:6333/books")
    assert "add" in str(exc.value) and "__iter__" in str(exc.value)


def test_repr_says_where_and_how_many(tmpdb):
    store = Knowledge(tmpdb)
    store.add(DOCS)
    assert "3 docs" in repr(store)

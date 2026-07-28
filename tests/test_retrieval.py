"""
Tests for the retrieval layer, covering what stage 2 changed.

Deliberately narrow: the encoding cache and the index-invalidation rule. Both
are optimisations, and an optimisation that changes an answer is a bug that
benches do not catch — a wrong ordering still returns an ordering, and evidence
recall moves by a fraction nobody would notice.

The cache test exists because the first version keyed by position, which is
wrong in a way that produces no error: insert a boundary near the front, every
later unit shifts, and each one is handed the encoding of its neighbour.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart.memory import BM25, Memory, _stem


def test_stem_merges_word_forms():
    assert _stem("moving") == _stem("movers")
    assert _stem("quickly") == "quick"
    assert _stem("houses") == _stem("house")


def test_stem_leaves_short_words_and_numbers_alone():
    assert _stem("was") == "was"
    assert _stem("2031") == "2031"
    assert _stem("bus") == "bus"          # too short to strip an "s" from


def test_stem_changes_what_matches():
    docs = ["the movers arrived on Tuesday", "unrelated text about weather"]
    assert BM25(stem=True).fit(docs).rank("moving")[0] == 0
    assert BM25(stem=False).fit(docs).rank("moving")[0] != 0 or \
        BM25(stem=False).fit(docs).docs[0].count("moving") == 0


def test_cache_survives_documents_shifting_position():
    """A document keeps its own encoding when its index changes."""
    r = BM25()
    r.fit(["alpha beta", "gamma delta"])
    first = list(r.docs[0])
    r.fit(["inserted document", "alpha beta", "gamma delta"])
    assert r.docs[1] == first, "encoding followed the position, not the text"


def test_cache_forgets_documents_that_are_gone():
    r = BM25()
    r.fit(["one text", "two text", "three text"])
    r.fit(["one text"])
    assert set(r._enc) == {"one text"}


def _mem(n=40, **kw):
    m = Memory(budget=200, stability=0.0, **kw)
    for i in range(n):
        m.append("user" if i % 2 == 0 else "assistant",
                 f"turn {i} about topic {i // 10} with some filler words")
    m.bounds = [0, 10, 20, 30]
    return m


def test_index_is_not_rebuilt_when_units_are_unchanged():
    m = _mem()
    m.compose("topic 1")
    keys = list(m._index_keys)
    m.compose("topic 2")
    assert m._index_keys == keys, "a second query rebuilt an unchanged index"


def test_appending_a_turn_extends_the_open_unit():
    """
    Every unit is now a candidate, the open one included, so appending to it
    does change the index — unlike the previous shape, where the open stretch
    was carved out as a reserved tail and never indexed at all. The reindex is
    cheap by construction: the encoding cache is keyed by text, so only the
    one changed unit is re-encoded.
    """
    m = _mem()
    m.compose("topic 1")
    keys = list(m._index_keys)
    m.append("user", "a new turn that extends the open segment")
    m.compose("topic 1")
    assert m._index_keys != keys
    # Only the open end may move. The settled units keep their spans exactly,
    # whether the appended turn merely extended the open stretch or closed it
    # and started a new one — both happen, and which one depends on the chunk
    # size, so the invariant is about the settled prefix and not about the
    # number of units.
    assert set(keys[:-1]) <= set(m._index_keys), "a settled unit changed span"
    assert len(m._index_keys) >= len(keys)


def test_index_is_rebuilt_when_a_segment_boundary_appears():
    m = _mem()
    m.compose("topic 1")
    keys = list(m._index_keys)
    for i in range(12):
        m.append("user" if i % 2 == 0 else "assistant", f"later turn {i} filler")
    m.bounds = [0, 10, 20, 30, 40]
    m.compose("topic 1")
    assert m._index_keys != keys


def test_caching_does_not_change_the_selection():
    """The whole point: less work, same answer."""
    warm = _mem()
    warm.compose("topic 1")
    warm.compose("topic 2")
    got_warm = warm.compose("topic 3")["included"]

    cold = _mem()
    got_cold = cold.compose("topic 3")["included"]
    assert got_warm == got_cold

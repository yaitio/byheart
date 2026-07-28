"""
Tests for rule 4 — when outside knowledge is worth mixing in.

The rule used to compare a supplied score against a constant, 0.35. The
constant was never measured, and measuring it showed two things: under the
default retriever the number had no scale to be on, and under one that does,
the ranges overlap, so no constant separates relevant material from irrelevant.
What separates them is whether the outside material beats what the conversation
already had.

These tests pin the two directions of that and the one thing it depends on:
both pools scored by a single index. Fitting them apart gives BM25 two idf
tables, and the comparison silently stops meaning anything — no error, just a
rule that admits everything or nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart.memory import Memory

TALK = "we walked the coastal path and argued about the weather forecast"


def _mem(pool, **kw):
    m = Memory(budget=600, stability=0,
               external=lambda q: [{"text": t, "source": "external"} for t in pool],
               **kw)
    for i in range(24):
        m.append("user" if i % 2 == 0 else "assistant", f"turn {i}: {TALK}")
    m.bounds = [0, 8, 16]
    return m


def _has_external(result):
    return any("external sources" in p["text"]
               for msg in result["messages"] for p in msg["parts"])


def test_irrelevant_material_is_kept_out():
    m = _mem(["Recipes for sourdough bread and rye starters."])
    assert not _has_external(m.compose("what did we decide about pricing?"))


def test_relevant_material_gets_in():
    m = _mem(["The pricing decision was to charge 55 a month."])
    assert _has_external(m.compose("what did we decide about pricing?"))


def test_relevant_material_loses_to_a_better_answer_in_the_conversation():
    """
    The comparison is against the conversation, not against zero.

    Outside material on the right topic is not automatically worth sending: if
    the conversation itself holds a closer match, adding a second source of the
    same fact spends budget and invites the model to weigh them.
    """
    m = _mem(["Somebody once mentioned a coastal path somewhere."])
    assert not _has_external(m.compose("what did we say about the coastal path?"))


def test_empty_and_absent_sources_are_both_fine():
    assert not _has_external(_mem([]).compose("anything"))
    m = Memory(budget=600, stability=0)
    for i in range(24):
        m.append("user" if i % 2 == 0 else "assistant", f"turn {i}: {TALK}")
    m.bounds = [0, 8, 16]
    assert not _has_external(m.compose("anything"))


def test_margin_widens_the_comparison():
    """A margin large enough admits material the plain comparison rejects."""
    pool = ["Somebody once mentioned a coastal path somewhere."]
    q = "what did we say about the coastal path?"
    assert not _has_external(_mem(pool).compose(q))
    assert _has_external(_mem(pool, external_margin=100.0).compose(q))


def test_external_block_comes_after_the_stable_prefix():
    """
    Rule 4's placement, which is the other half of the rule.

    Outside material varies with the query, so anything behind it in the array
    is invalidated in the provider's cache every turn. It therefore has to sit
    past ``stable_upto`` — and the query itself stays last.
    """
    m = _mem(["The pricing decision was to charge 55 a month."])
    r = m.compose("what did we decide about pricing?")
    texts = [p["text"] for msg in r["messages"] for p in msg["parts"]]
    where = next(i for i, t in enumerate(texts) if "external sources" in t)
    assert where > r["stable_upto"]
    assert where < len(texts) - 1

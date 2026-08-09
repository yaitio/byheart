"""
Tests for the graph store.

Three things carry the weight, and each is a place where an append-only log
quietly stops being one:

  * **identity is resolved at read time, never in the log** — a merge found
    late must not rewrite the edges that used the old name;
  * **``seq`` is never reused**, so forgetting leaves a tombstone rather than
    a hole that renumbers everything after it;
  * **the graph and the retriever agree on what a word is** — two tokenizers
    would let the graph find entities the lexical index cannot then score, and
    nothing in the output would say so.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart.graph import Graph
from yait_byheart.knowledge import Knowledge

EDGES = [
    {"s": "Oslo", "p": "capital_of", "o": "Norway",
     "src": "geo#p1", "q": "Oslo is the capital of Norway."},
    {"s": "Norway", "p": "borders", "o": "Sweden", "src": "geo#p2"},
    {"s": "Sweden", "p": "capital_of_is", "o": "Stockholm", "src": "geo#p3"},
]


@pytest.fixture
def g():
    with tempfile.TemporaryDirectory() as d:
        yield Graph(Path(d) / "edges.jsonl")


# ── the log ──────────────────────────────────────────────────────────────────

def test_edges_round_trip_through_disk(g):
    assert g.add(EDGES) == 3
    again = Graph(g.path)
    assert len(again) == 3
    assert {e["p"] for e in again} == {"capital_of", "borders", "capital_of_is"}


def test_seq_is_assigned_and_never_repeats(g):
    g.add(EDGES)
    g.add([{"s": "Sweden", "p": "borders", "o": "Finland"}])
    seqs = [json.loads(l)["seq"] for l in g.path.read_text().splitlines()]
    assert seqs == [0, 1, 2, 3]


def test_an_edge_needs_its_three_parts(g):
    for broken in ({"s": "a", "p": "b"}, {"s": "a", "o": "c", "p": " "}):
        with pytest.raises(ValueError):
            g.add([broken])


def test_unknown_fields_are_kept_not_dropped(g):
    g.add([{**EDGES[0], "page": 7}])
    assert next(iter(g))["x"]["page"] == 7


# ── what real structured data needed (phase 2.5) ─────────────────────────────

def test_qualifiers_survive_the_round_trip(g):
    # 18.7 % of 2 548 real Wikidata statements carry one. Without this,
    # "Bach worked in Leipzig" loses the years that made it answerable.
    g.add([{**EDGES[0], "qual": {"start": ["1723"], "end": ["1750"]}}])
    got = next(iter(Graph(g.path)))
    assert got["qual"] == {"start": ["1723"], "end": ["1750"]}


def test_a_qualifier_must_be_a_map(g):
    with pytest.raises(TypeError):
        g.add([{**EDGES[0], "qual": "1723"}])


def test_rank_is_kept_apart_from_confidence(g):
    # `c` is how sure the extractor was; rank is where a curator stands on a
    # contested fact. Folding them loses the distinction where it matters.
    g.add([{**EDGES[0], "c": 0.4, "rank": "deprecated"}])
    got = next(iter(Graph(g.path)))
    assert got["rank"] == "deprecated" and got["c"] == 0.4


def test_the_default_rank_is_not_written(g):
    g.add([{**EDGES[0], "rank": "normal"}])
    assert "rank" not in next(iter(g))


def test_an_unknown_rank_is_refused(g):
    with pytest.raises(ValueError):
        g.add([{**EDGES[0], "rank": "probably"}])


def test_a_half_written_last_line_does_not_break_the_log(g):
    g.add(EDGES)
    with g.path.open("a", encoding="utf-8") as fh:
        fh.write('{"s": "x", "p": trunc')
    assert len(Graph(g.path)) == 3


# ── identity ─────────────────────────────────────────────────────────────────

def test_an_alias_merges_without_touching_the_edges(g):
    g.add(EDGES)
    before = g.path.read_text()
    g.alias("the capital of Norway", "Oslo")
    assert g.path.read_text() == before          # edges untouched
    assert g.canonical("the capital of Norway") == "Oslo"
    assert "geo#p1" in g.sources_for("the capital of Norway")


def test_the_plainer_name_becomes_canonical(g):
    g.add(EDGES)
    g.alias("the capital of Norway", "Oslo")
    assert g.canonical("Oslo") == "Oslo"


def test_a_merge_found_late_reaches_edges_written_earlier(g):
    # The whole reason identity is not baked into the log.
    g.add([{"s": "the capital", "p": "hosts", "o": "Parliament", "src": "a"}])
    g.add([{"s": "Oslo", "p": "capital_of", "o": "Norway", "src": "b"}])
    assert g.neighbours("Oslo") == {"Norway"}
    g.alias("the capital", "Oslo")
    assert g.neighbours("Oslo") == {"Norway", "Parliament"}
    assert g.sources_for("Oslo") == {"a", "b"}


def test_a_wrong_merge_is_undone_by_appending_a_denial(g):
    g.add(EDGES)
    g.alias("Bergen", "Oslo")                      # wrong
    assert g.canonical("Bergen") == g.canonical("Oslo")
    g.alias("Bergen", "Oslo", retract=True)        # appended, not deleted
    assert g.canonical("Bergen") != g.canonical("Oslo")
    # The mistaken line stays: a reader can see the question was settled.
    assert len(g.alias_path.read_text().strip().splitlines()) == 2


def test_a_denial_reaches_a_claim_written_before_it(g):
    # Union-find cannot un-merge, so retractions have to be collected before
    # any merging happens rather than applied in log order.
    g.add(EDGES)
    g.alias("Bergen", "Oslo")
    g.alias("Bergen", "Oslo", retract=True)
    assert g.canonical("Bergen") == "Bergen"


def test_a_denial_does_not_split_names_joined_another_way(g):
    g.add(EDGES)
    g.alias("A", "B")
    g.alias("B", "C")
    g.alias("A", "C", retract=True)      # denies one pair, not the chain
    assert g.canonical("A") == g.canonical("C")


def test_an_alias_needs_both_names(g):
    with pytest.raises(ValueError):
        g.alias("", "Oslo")


# ── walking ──────────────────────────────────────────────────────────────────

def test_neighbours_by_hops(g):
    g.add(EDGES)
    assert g.neighbours("Oslo") == {"Norway"}
    assert g.neighbours("Oslo", 2) == {"Norway", "Sweden"}
    assert "Stockholm" in g.neighbours("Oslo", 3)


def test_a_path_across_documents(g):
    # The multihop case: nothing states Oslo and Stockholm together.
    g.add(EDGES)
    assert g.path_between("Oslo", "Stockholm") == \
        ["Oslo", "Norway", "Sweden", "Stockholm"]


def test_no_path_within_the_limit_is_none(g):
    g.add(EDGES)
    assert g.path_between("Oslo", "Stockholm", max_hops=2) is None
    assert g.path_between("Oslo", "Nowhere") is None


def test_sources_widen_with_hops(g):
    g.add(EDGES)
    assert g.sources_for("Oslo") == {"geo#p1"}
    assert g.sources_for("Oslo", hops=1) == {"geo#p1", "geo#p2"}


def test_mentions_uses_the_retrievers_stemmer(g):
    # "borders" and "border" must reach the same node, or the graph finds
    # entities the lexical index will not then score.
    g.add(EDGES)
    assert "Norway" in g.mentions("what about norways borders")


# ── forgetting ───────────────────────────────────────────────────────────────

def test_forget_erases_the_quote_and_leaves_a_tombstone(g):
    g.add(EDGES)
    assert g.forget("geo#p1") == 1
    assert len(g) == 2
    on_disk = [json.loads(l) for l in g.path.read_text().splitlines()]
    dead = [e for e in on_disk if e.get("dead")]
    assert len(dead) == 1 and dead[0]["q"] == ""       # the sentence is gone
    assert dead[0]["seq"] == 0                          # the slot is not reused


def test_a_forgotten_edge_stops_being_reachable(g):
    g.add(EDGES)
    g.forget("geo#p2")
    assert g.neighbours("Norway") == {"Oslo"}
    assert g.path_between("Oslo", "Stockholm") is None


def test_forgetting_survives_a_reload(g):
    g.add(EDGES)
    g.forget("geo#p1")
    assert len(Graph(g.path)) == 2


def test_a_new_edge_after_forgetting_does_not_reuse_the_slot(g):
    g.add(EDGES)
    g.forget("geo#p1")
    g.add([{"s": "Finland", "p": "borders", "o": "Sweden"}])
    seqs = [json.loads(l)["seq"] for l in g.path.read_text().splitlines()]
    assert seqs == [0, 1, 2, 3]


# ── the pack ─────────────────────────────────────────────────────────────────

def test_the_manifest_describes_what_is_there(g):
    g.add(EDGES)
    g.alias("the capital", "Oslo")
    got = g.manifest()
    assert got["version"] == 1
    assert got["edges"] == 3 and got["aliases"] == 1
    assert got["with_quote"] == 1 and got["with_source"] == 3
    assert got["relations"] == ["borders", "capital_of", "capital_of_is"]


def test_the_manifest_counts_tombstones_apart(g):
    g.add(EDGES)
    g.forget("geo#p1")
    got = g.manifest()
    assert got["edges"] == 2 and got["tombstones"] == 1


def test_aliases_live_in_their_own_file(g):
    # A pack drops a layer by leaving out a file, not by being rebuilt.
    g.add(EDGES)
    g.alias("the capital", "Oslo")
    assert g.alias_path.exists() and g.alias_path != g.path
    # No alias record in the edge log. Checked by shape, not by substring —
    # "the capital" also occurs inside a quote, which is not a leak.
    assert all("alias" not in json.loads(l)
               for l in g.path.read_text().splitlines())
    assert "the capital" in g.alias_path.read_text()


# ── the join back to the corpus ──────────────────────────────────────────────

def test_a_walk_ends_in_passages_not_paraphrase(g):
    with tempfile.TemporaryDirectory() as d:
        store = Knowledge(Path(d) / "k.db")
        store.add([
            {"text": "Oslo is the capital of Norway.", "source": "geo#p1"},
            {"text": "Norway borders Sweden to the east.", "source": "geo#p2"},
            {"text": "Stockholm is the capital of Sweden.", "source": "geo#p3"},
        ])
        g.add(EDGES)

        # Two hops from Oslo reaches Sweden; the answer is the sentence that
        # said so, retrieved from the corpus, not something the graph wrote.
        locators = g.sources_for("Oslo", hops=2)
        assert locators == {"geo#p1", "geo#p2", "geo#p3"}
        texts = [d["text"] for d in store if d["source"] in locators]
        assert any("Stockholm" in t for t in texts)


# ── selectivity at a vocabulary size the toy graphs never reach ──────────────

def _crowded(g, common: int = 200, total: int = 3000):
    """
    A graph whose node names are prose, the way an extracted one is.

    Every test above builds a handful of nodes with distinctive names, which
    is the shape that hid a real defect for weeks: the entry-point filter was
    a *share of the vocabulary*, so it bit at three hundred nodes and let
    thousands through at twenty thousand. Nothing here is exotic — it is only
    large enough for the difference to exist.
    """
    edges = []
    for i in range(total):
        mark = "quarterly" if i < common else f"unit{i}"
        edges.append({"s": f"{mark} report {i}", "p": "mentions",
                      "o": f"figure {i}", "src": f"doc#{i}"})
    g.add(edges)
    return g


def test_a_crowded_word_cannot_flood_the_entry_point(g):
    _crowded(g)
    # "quarterly" names two hundred nodes out of three thousand — under the
    # old ceiling of a tenth of the vocabulary it passed as *distinguishing*
    # and emptied all two hundred into the result.
    hits = g.mentions("what did the quarterly report say")
    assert len(hits) <= 32, f"entry point flooded: {len(hits)} entities"


# There is deliberately no assertion here on how much of the graph the walk
# reaches, though that is the quantity that actually mattered — 99 % of a real
# corpus before the fix. Reach after one hop is a property of how densely the
# corpus interconnects, and a synthetic graph cannot honestly reproduce it: on
# the one built above the old code reaches 7 %, so the assertion would pass on
# the defect it was written to catch. A test that green-lights broken code is
# worse than no test. The seed count above is the part that can be checked
# here; reach is checked on real corpora by the harness.


def test_a_distinctive_name_still_wins_outright(g):
    _crowded(g)
    # Narrowing must not cost precision: a word carried by one node returns
    # that node, ranked above the crowd rather than buried in it.
    assert "unit2500 report 2500" in g.mentions("tell me about unit2500")


def test_a_query_of_only_common_words_does_not_flood_either(g):
    _crowded(g, common=2500, total=3000)
    # Every word here is carried by most of the vocabulary, so nothing passes
    # the ceiling and the fallback decides. Returning the fallback whole gave
    # back 3 000 of 3 000 nodes — the same defect, one branch to the left.
    hits = g.mentions("quarterly report")
    assert 0 < len(hits) <= 32, f"fallback flooded: {len(hits)} entities"


def test_the_entry_point_is_stable_across_runs(g):
    _crowded(g)
    q = "what did the quarterly report say"
    assert g.mentions(q) == g.mentions(q)

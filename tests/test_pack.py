"""
Tests for the distributable form.

Three properties carry it, and each exists because of a specific way a pack
you did not build can be wrong:

  * **index-only is a file you leave out.** If dropping the quotes meant
    rebuilding into another format, nobody would do it, and packs over
    copyrighted corpora would either not exist or would ship the text.
  * **a removed record is detectable.** A per-file digest catches an edited
    line; only a chain catches a deleted one, and quietly missing what it
    found is what a tampered pack does.
  * **verification reports rather than raises.** A reader wants to know which
    part disagrees, not that something did.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart import Graph, Knowledge, pack

EDGES = [
    {"s": "Oslo", "p": "capital_of", "o": "Norway", "src": "geo#p1",
     "q": "Oslo is the capital of Norway."},
    {"s": "Norway", "p": "borders", "o": "Sweden", "src": "geo#p2",
     "q": "Norway borders Sweden."},
    {"s": "Sweden", "p": "capital_of_is", "o": "Stockholm", "src": "geo#p3"},
]


@pytest.fixture
def built():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        g = Graph(d / "g.jsonl")
        g.add(EDGES)
        g.alias("the capital of Norway", "Oslo")
        yield g, d


# ── the shape ────────────────────────────────────────────────────────────────

def test_a_pack_is_four_files(built):
    g, d = built
    pack.write(d / "p", g, about="geography", by="tests", licence="CC0")
    assert sorted(p.name for p in (d / "p").iterdir()) == [
        "aliases.jsonl", "edges.jsonl", "manifest.json", "quotes.jsonl"]


def test_the_manifest_says_what_it_is(built):
    g, d = built
    man = pack.write(d / "p", g, about="geography", by="tests", licence="CC0")
    assert man["format"] == 1 and man["about"] == "geography"
    assert man["licence"] == "CC0" and man["by"] == "tests"
    assert man["counts"]["edges"] == 3 and man["counts"]["aliases"] == 1
    assert man["counts"]["relations"] == ["borders", "capital_of",
                                          "capital_of_is"]


def test_no_quoted_text_lives_in_the_edge_file(built):
    # The whole point of the split: dropping one file drops every sentence.
    g, d = built
    pack.write(d / "p", g)
    body = (d / "p" / "edges.jsonl").read_text()
    assert "Oslo is the capital" not in body
    assert "Oslo is the capital" in (d / "p" / "quotes.jsonl").read_text()


def test_index_only_writes_no_source_text_at_all(built):
    g, d = built
    man = pack.write(d / "p", g, quotes=False)
    assert man["index_only"] is True
    assert (d / "p" / "quotes.jsonl").read_text() == ""
    whole = "".join(f.read_text() for f in (d / "p").iterdir())
    assert "Oslo is the capital" not in whole
    assert "Oslo" in whole                     # names and relations remain


def test_a_corpus_is_recorded_by_reference_not_copied(built):
    g, d = built
    store = Knowledge(d / "k.db")
    store.add([{"text": "Oslo is the capital of Norway.", "source": "geo#p1"}])
    man = pack.write(d / "p", g, corpus=store)
    assert man["corpus"]["passages"] == 1
    assert not (d / "p" / "k.db").exists()


# ── reading back ─────────────────────────────────────────────────────────────

def test_a_pack_reads_back_into_a_graph(built):
    g, d = built
    pack.write(d / "p", g)
    got = pack.read(d / "p")
    assert len(got) == 3
    assert got.neighbours("Oslo") == {"Norway"}
    assert next(e for e in got if e["s"] == "Oslo")["q"].startswith("Oslo is")


def test_an_index_only_pack_still_walks(built):
    g, d = built
    pack.write(d / "p", g, quotes=False)
    got = pack.read(d / "p")
    assert got.path_between("Oslo", "Stockholm") == \
        ["Oslo", "Norway", "Sweden", "Stockholm"]
    assert all(not e.get("q") for e in got)


def test_reading_into_a_new_location_copies(built):
    g, d = built
    pack.write(d / "p", g)
    got = pack.read(d / "p", into=d / "mine.jsonl")
    assert (d / "mine.jsonl").exists() and len(got) == 3


# ── integrity ────────────────────────────────────────────────────────────────

def test_an_untouched_pack_verifies(built):
    g, d = built
    pack.write(d / "p", g)
    got = pack.verify(d / "p")
    assert got["ok"] and got["chain"] == "ok"
    assert set(got["files"].values()) == {"ok"}


def test_an_index_only_pack_verifies_without_its_quotes(built):
    g, d = built
    pack.write(d / "p", g, quotes=False)
    (d / "p" / "quotes.jsonl").unlink()
    got = pack.verify(d / "p")
    assert got["ok"], got["problems"]


def test_an_edited_line_is_caught_by_the_file_digest(built):
    g, d = built
    pack.write(d / "p", g)
    f = d / "p" / "edges.jsonl"
    f.write_text(f.read_text().replace("Norway", "Denmark"))
    got = pack.verify(d / "p")
    assert not got["ok"] and got["files"]["edges.jsonl"] == "CHANGED"


def test_a_removed_record_is_caught_by_the_chain(built):
    # The attack a per-file checksum cannot see on its own: a pack quietly
    # missing what it found. Both signals fire, and the chain names it.
    g, d = built
    man = pack.write(d / "p", g)
    f = d / "p" / "edges.jsonl"
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    # even with the file digest repaired, the chain still refuses
    man["files"]["edges.jsonl"] = pack._sha(f)
    (d / "p" / "manifest.json").write_text(json.dumps(man))
    got = pack.verify(d / "p")
    assert not got["ok"]
    assert got["chain"] == "BROKEN"
    assert any("removed or reordered" in p for p in got["problems"])


def test_a_quote_can_change_without_breaking_the_chain(built):
    # Quotes are outside the chain on purpose: an index-only pack and a full
    # one describe the same structure and must chain identically, or the two
    # forms could not be verified against one published digest.
    g, d = built
    full = pack.write(d / "p1", g)
    index_only = pack.write(d / "p2", g, quotes=False)
    assert full["chain"] == index_only["chain"]


def test_a_missing_manifest_is_reported_not_raised(built):
    g, d = built
    pack.write(d / "p", g)
    (d / "p" / "manifest.json").unlink()
    got = pack.verify(d / "p")
    assert not got["ok"] and "no manifest.json" in got["problems"]


# ── identity ─────────────────────────────────────────────────────────────────

def test_the_published_digest_identifies_the_pack(built):
    g, d = built
    pack.write(d / "p", g, about="geography")
    published = pack.digest_of(d / "p")
    assert pack.verify(d / "p", expect=published)["published"] is True


def test_a_pack_that_is_consistent_but_not_the_published_one_is_caught(built):
    # Internal consistency is something a forger can also arrange. Only the
    # digest obtained from where the pack was announced settles it.
    g, d = built
    pack.write(d / "p1", g, about="geography")
    g.add([{"s": "Oslo", "p": "population", "o": "700000"}])
    pack.write(d / "p2", g, about="geography")
    assert pack.verify(d / "p2")["ok"]                       # self-consistent
    got = pack.verify(d / "p2", expect=pack.digest_of(d / "p1"))
    assert not got["ok"]
    assert any("not the manifest that was published" in p
               for p in got["problems"])

"""
A2.5 — the same corpus, the same model, a **closed relation vocabulary**.

The untyped extraction coined 12 403 distinct relation types over 25 381
edges: every second edge invented one, so `plays_for`, `team` and `position`
became three edges where a typed graph needs one, and the walk could not be
filtered by relation the way the RFC walk filters on `obsoletes`/`updates` —
which is the filter that made the RFC result possible.

This changes exactly one thing: the prompt hands the model a registry and
forbids anything outside it. Same articles, same `gpt-oss-120b`, same
chunking, same attribution check, same budget policy.

    python eval/extract_mhrag_typed.py --estimate
    python eval/extract_mhrag_typed.py --workers 28

**Gate before any score.** If the graph still carries more than ~50 distinct
relations, the prompt failed to hold the model to the schema and the
hypothesis is untested rather than refuted. The count is printed first.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import extract_mhrag as base                                # noqa: E402

#: Twenty-four relations, chosen to cover what this corpus is about — business,
#: technology, sport, entertainment, courts — at the grain a question can name.
#: Deliberately coarse: a vocabulary that splits `plays_for` from `team` is the
#: failure being fixed, not a finer instrument.
REGISTRY = (
    # people and organisations
    "works_at", "role_is", "founded", "member_of", "succeeded_by",
    # money and corporate action
    "owns", "acquired", "invested_in", "partnered_with", "valued_at",
    # products and events
    "launched", "discontinued", "priced_at", "announced",
    # courts and accusations
    "accused_of", "charged_with", "convicted_of", "sued",
    # sport
    "plays_for", "competed_against", "coached_by",
    # place, time, discourse
    "located_in", "occurred_on", "said_about",
)

base.OUT = HERE / "data" / "mhrag_edges_typed.jsonl"
base.PROMPT = """\
Below is one news article, split into passages, each tagged by its id.

Extract the facts it states as triples. Return JSON only: a list of objects
with keys "s", "p", "o", "src".

  s     the subject — a person, company, product, place or organisation
  p     the relation, and it MUST be one of the listed relations, verbatim
  o     the object — an entity, amount, event or condition
  src   the id of the passage the fact came from, exactly as tagged

The only permitted relations are:

""" + "\n".join(f"  {r}" for r in REGISTRY) + """

Rules:
- if no listed relation fits a fact, leave that fact out — do not invent a
  relation, do not adapt one by adding words, do not return a synonym;
- one fact per triple, and only facts the article actually states;
- do not invent a passage id; use the one that states the fact;
- name entities in full ("Sam Bankman-Fried", not "he", not "the founder"),
  because the same entity appears in other articles and must match;
- prefer facts connecting two named entities over facts about one;
- skip boilerplate, bylines, subscription notices and navigation text.

Article:
"""

if __name__ == "__main__":
    base.main()

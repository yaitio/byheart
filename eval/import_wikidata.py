"""
Phase 2.5 — does the edge schema survive data it did not produce?

Everything in the graph so far was shaped by us, which is the worst possible
evidence that the shape is right. Wikidata is the hardest available input: it
is the catalogue layer for exactly the domains a knowledge pack would cover,
it is free and openly licensed, and its statement model is richer than a
triple in three specific ways. If the schema survives it, it survives most
things; where it does not, better to learn it now than after read paths are
built on top.

    python eval/import_wikidata.py

The report is the point, not the import. It counts what fits, what is dropped,
and what is dropped *silently* — the third being the only kind that matters,
because a loss you can see is a decision and a loss you cannot is a bug that
surfaces months later as an answer nobody can explain.
"""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from yait_byheart.graph import Graph          # noqa: E402

API = "https://www.wikidata.org/w/api.php"
UA = "byheart-schema-test/0.1 (research; https://github.com/yaitio/byheart)"

# One per catalogue domain the pack idea named — music, art, film, literature,
# science — so a fit on one subject cannot pass for a fit in general.
ENTITIES = ["Q1339", "Q762", "Q42", "Q11424", "Q937"]


def _flat(snaks: list) -> list:
    """A qualifier's values, flattened to something JSON-plain."""
    out = []
    for sn in snaks:
        v = (sn.get("datavalue") or {}).get("value")
        if isinstance(v, dict):
            v = v.get("id") or v.get("time") or v.get("amount") or json.dumps(v)
        out.append(v)
    return out


def fetch(ids: "list[str]") -> dict:
    url = API + "?" + urllib.parse.urlencode({
        "action": "wbgetentities", "ids": "|".join(ids),
        "format": "json", "props": "labels|claims"})
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["entities"]


def main() -> None:
    print(f"fetching {len(ENTITIES)} entities from Wikidata\n")
    entities = fetch(ENTITIES)

    counts = Counter()
    lost_examples: "dict[str, str]" = {}
    edges, aliases = [], []

    for qid, ent in entities.items():
        labels = ent.get("labels") or {}
        name = (labels.get("en") or {}).get("value") or qid
        counts["entities"] += 1
        counts["labels"] += len(labels)
        for lang, lab in labels.items():
            if lang != "en":
                aliases.append((lab["value"], name))

        for pid, statements in (ent.get("claims") or {}).items():
            for st in statements:
                counts["statements"] += 1
                snak = st.get("mainsnak") or {}
                value = (snak.get("datavalue") or {}).get("value")
                if snak.get("snaktype") != "value" or value is None:
                    # "no value" and "unknown value" are assertions in
                    # Wikidata — "this person had no children" is a fact. A
                    # triple cannot say it: an absent edge and an asserted
                    # absence look identical.
                    counts["novalue_or_unknown"] += 1
                    lost_examples.setdefault(
                        "novalue", f"{name} {pid} = {snak.get('snaktype')}")
                    continue

                obj = (value.get("id") if isinstance(value, dict) and "id" in value
                       else value.get("time") if isinstance(value, dict) and "time" in value
                       else value.get("amount") if isinstance(value, dict) and "amount" in value
                       else value if isinstance(value, str) else json.dumps(value))
                edge = {"s": name, "p": pid, "o": str(obj), "src": f"wikidata:{qid}"}

                if st.get("qualifiers"):
                    counts["with_qualifiers"] += 1
                    edge["qual"] = {q: _flat(qs) for q, qs in st["qualifiers"].items()}
                    lost_examples.setdefault(
                        "qualifiers",
                        f"{name} {pid} → {obj}  + {list(st['qualifiers'])[:3]}")
                if st.get("rank") and st["rank"] != "normal":
                    counts[f"rank_{st['rank']}"] += 1
                    edge["rank"] = st["rank"]
                    lost_examples.setdefault(
                        "rank", f"{name} {pid} → {obj}  rank={st['rank']}")
                if st.get("references"):
                    counts["with_references"] += 1
                edges.append(edge)

    with tempfile.TemporaryDirectory() as d:
        g = Graph(Path(d) / "wd.jsonl")
        g.add(edges)
        for alias, of in aliases[:5000]:
            g.alias(alias, of, src="wikidata:label")
        man = g.manifest()

        print(f"{'':<34}{'count':>8}")
        print(f"  {'entities':<32}{counts['entities']:>8}")
        print(f"  {'statements':<32}{counts['statements']:>8}")
        print(f"  {'edges written':<32}{man['edges']:>8}")
        print(f"  {'labels seen':<32}{counts['labels']:>8}")
        print(f"  {'aliases indexed':<32}{man['aliases']:>8}")

        kept_q = sum(1 for e in g if e.get("qual"))
        kept_r = sum(1 for e in g if e.get("rank"))
        print(f"  {'qualifiers carried through':<32}{kept_q:>8}")
        print(f"  {'ranks carried through':<32}{kept_r:>8}")

        print("\nwhat the schema still cannot hold")
        rows = [
            ("no-value / unknown-value", counts["novalue_or_unknown"], "novalue"),
            ("references on a statement", counts["with_references"], None),
        ]
        total = max(1, counts["statements"])
        for label, n, key in rows:
            print(f"  {label:<32}{n:>8}   {n/total:>6.1%}"
                  + (f"   e.g. {lost_examples[key][:60]}" if key and key in lost_examples else ""))

        print("\nwhat it holds without help")
        plain = counts["statements"] - counts["with_qualifiers"] - counts["novalue_or_unknown"]
        print(f"  plain triples                   {plain:>8}   {plain/total:>6.1%}")
        print(f"  cross-language names in the alias log — {man['aliases']} of "
              f"{counts['labels']} labels")

    print("""
verdict — the schema was changed, twice, before read paths were built on it

  Qualifiers were the break and not an edge case: 476 of 2 548 statements
  carried one. `qual` is now an opaque map on the edge — opaque because the
  vocabulary belongs to whoever produced the data, and inventing our own
  would guarantee a lossy translation on the way in.

  Rank is a second field, not the same one as `c`. `c` is how sure the
  extractor was; rank is where a curator stands when sources disagree. 34
  statements carry a non-default one, and every one is a fact somebody
  argued about — which our own graph will meet the moment two sources
  conflict.

  Two gaps remain, both stated rather than closed:

  * **no-value / unknown-value**, 3 statements. Wikidata can assert that
    something *has* no value, and an edge store cannot tell that apart from
    having nothing to say. It needs a different primitive — an assertion
    about absence is not an edge — and at 0.1 % it is not worth inventing
    one yet.
  * **references**, 655 statements. `src` holds one locator; a Wikidata
    statement can cite four. Collapsing them keeps provenance but loses
    corroboration, and how much that matters depends on whether packs are
    ever traded, which is not decided.

  What fitted with no help at all is the alias log: 836 of 840 labels, in
  hundreds of languages, land in it unchanged. That is cross-language entity
  matching for free, in the one place lexical retrieval was measured to be
  not weak but absent — English 0.714 against Russian 0.143, and 0 of 6 on
  Russian questions carrying no Latin token.""")


if __name__ == "__main__":
    main()

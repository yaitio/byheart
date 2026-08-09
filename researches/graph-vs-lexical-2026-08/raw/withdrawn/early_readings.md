# B0 and A1 — the two free gates

Both run 2026-08-08 on `gpt-oss-120b` where a model was needed at all. Neither
needed one.

## B0 — is our harness comparable to theirs?

Plain BM25 over LoCoMo turns, n=300 sampled across all ten conversations,
balanced by category, seed 20260806.

| top-k | our BM25 |
|---:|---:|
| 5 | 0.364 |
| **10** | **0.445** |
| 20 | 0.524 |
| 30 | 0.568 |

graphify publishes **0.362** for BM25 at recall@10.

**Verdict: comparable, and a correction to what this repository has claimed.**
`graphify_locomo.py` says their baseline "does not reproduce (0.362 published
against 0.577–0.679 in every reasonable reading here)". That range was taken
with *segments* as the retrieval unit — a segment carries a median of 81 turns
— so it compared their ten units against far more text. At the matched unit
and matched k the gap is 0.445 against 0.362: 23 %, not 2×.

Our top-5 (0.364) lands on their top-10 (0.362), which is what a retrieval unit
about twice the size of a turn would produce. Goal B is defensible; the
remaining difference is granularity and should be stated as such.

## A1 — can we traverse a correct graph?

The RFC graph: 2 577 edges, every one declared in a document header
(`Obsoletes:`, `Updates:`) or by an explicit citation. The truth is exact and
no model participates. 154 questions.

| class | n | 1 hop | 2 hops | 3 hops |
|---|---:|---:|---:|---:|
| multihop | 101 | **1.000** | 1.000 | 1.000 |
| aggregate (chains) | 32 | 0.385 | 0.500 | 0.500 |
| local | 21 | 0.000 | 0.000 | 0.000 |

**Traversal is not the bottleneck.** Where the question names an entity, the
walk reaches the gold evidence — multihop is perfect at one hop, and for the
chain `RFC 4507 → RFC 5077 → RFC 8446` the far end is reached at two.

**The entry point is.** Of 32 chain questions, **16 name no entity that exists
in the graph** — "Track how the description of the 3xx class of status codes
developed across the HTTP specifications" has a gold answer of RFC 1945 / 2616
/ 9110 and mentions none of them. Lowering the selectivity threshold to zero
still finds nothing, because there is nothing to find. That is not a defect in
entity spotting; it is a property of graph-first retrieval.

`local` scoring 0.000 is correct behaviour, not a failure: those questions ask
about content ("the maximum total length of a domain name") and name no
document. They are excluded from any traversal claim.

**Widening floods.** From one entity: 10 neighbours at one hop, ~190 at two,
~270 at three, because `cites` is far denser than `obsoletes`. Recall barely
moves past two hops while precision collapses.

## What A1 changes

A graph is not a retrieval system. **It is an expansion mechanism that needs a
lexical anchor**, and it can only ever reach outward from what something else
already found.

This predicts, rather than merely fits, every graph result measured here so
far: GRAPH alone equals RAG alone equals hybrid, to three decimals, on LoCoMo —
because the graph's contribution is bounded by the entry points lexical search
supplies, and on those questions lexical search had already found them.

It also means the A2 prediction should be stated more precisely than "the graph
wins on linking". The graph can only win where **the question names an entity
that the answer's evidence does not mention**. MultiHop-RAG inference questions
name their entities by attribute across outlets, so this is testable — but the
share of questions with a usable entry point is now a quantity worth measuring
before reading anything into the accuracy.

---

# A1b — graph against RAG, where the graph is most favoured

The question A1 could not answer: the walk *reaches* the evidence, but does it
reach more of it than plain lexical search? Run on the corpus that favours a
graph as much as any corpus here can — RFC relations are declared in document
headers, so no extraction error is possible — with 133 questions that are
multi-hop by construction and one shared cap of 10 units for every arm.

| arm | multihop | aggregate | all | paired vs RAG |
|---|---:|---:|---:|---:|
| RAG (BM25) | 0.297 | 0.284 | 0.294 | 0–0 |
| **GRAPH (walk)** | **0.446** | 0.305 | **0.412** | **17–0** |
| GRAPH + widening | 0.446 | **0.346** | **0.422** | 17–0 |

**Seventeen discordant pairs, all one way.** Sign test p ≈ 1.5e-5, against the
threshold of six pairs this study set for itself. Multi-hop recall rises by
half, 0.297 → 0.446, and no question is worse.

**This is the first scenario measured here where the graph beats search.** It
settles the question the whole programme turns on: a second retrieval
mechanism is not redundant. When the edges are right and the question needs
several documents joined by a declared relation, the walk finds what lexical
ranking cannot.

**It does not settle whether an *extracted* graph does the same.** RFC edges
are free and exact. That is now the single open variable.

**And it re-reads the LoCoMo null.** That result was not "graphs do not work";
it was "on dialogue, with extracted edges, the graph added nothing" — two
conditions differing from RFC at once, layer and edge provenance. A2 changes
only one of them: the edges stay extracted, the corpus becomes documents. So
A2 now measures how much of this gain extraction costs, rather than whether a
gain exists.

Widening helps chains (0.305 → 0.346) and leaves multi-hop untouched — the
same non-interaction phase 4 measured.

---

# A2 — the same graph, extracted instead of declared

MultiHop-RAG: 606 of 609 articles extracted by `gpt-oss-120b` for $0.44,
25 381 edges, 42 per article. 816 inference questions, each needing three
distinct articles. One cap of 10 articles for every arm. The graph supplies
candidates; the same BM25 index ranks them, so the comparison is about *reach*,
not about volume.

| arm | recall | fully answered | paired vs RAG |
|---|---:|---:|---:|
| RAG (BM25) | **0.734** | 0.400 | 0–0 |
| GRAPH (walk) | 0.728 | 0.390 | 3–11 |
| hybrid | 0.734 | 0.400 | **0–0** |

The graph is marginally *worse* — eleven questions lexical search closes that
the walk does not, three the other way, sign test p ≈ 0.06. The hybrid matches
plain search to three decimals with zero discordant pairs: within the cap, the
graph contributes nothing lexical ranking had not already found.

## The two runs together

| corpus | edges | multi-hop recall, RAG → GRAPH | paired |
|---|---|---|---:|
| RFC | **declared in headers** | 0.297 → **0.446** | **17–0** |
| MultiHop-RAG | **extracted by a model** | 0.734 → 0.728 | 3–11 |

Same traversal code, same cap, both document corpora, both multi-hop by
construction. The variable is where the edges came from.

**Extraction costs the entire gain.** Not part of it — all of it.

This also disposes of the excuse offered for the LoCoMo null. That result was
read as "the wrong layer"; it was not. The layer changed here and the null
survived. What both nulls share is that a model built the edges.

## Why, in the extraction's own numbers

**12 403 distinct relation types over 25 381 edges** — every second edge coins
a new one. `plays_for`, `team`, `position` are three edges where the graph
needs one. A graph whose relations are free-form phrasings connects
syntactically and not semantically, and it cannot be filtered by relation the
way the RFC walk filtered on `obsoletes`/`updates` — the filter that made the
RFC result possible.

**Only 30 % of nodes appear in more than one article.** The remaining 15 000
are dead weight in a traversal.

## Standing

The graph earns its place **where relations are declared** — specifications,
codebases, structured sources with an explicit relation vocabulary. It does not
earn its place as a general mechanism laid over model extraction, and byheart
should say so rather than ship it as a default.

Open, and cheap: whether a *constrained* extraction — a fixed relation
vocabulary of a few dozen types instead of twelve thousand — recovers the gain.
That is one prompt change and one re-run, about $0.50.

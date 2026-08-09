# Hypothesis — a typed graph could overtake BM25 on extracted edges

Recorded 2026-08-09, **before any run**, so the outcome cannot be explained
after the fact.

## The claim

On MultiHop-RAG, where edges must be extracted, the graph lost to plain BM25
(0.648 against 0.749, 8–115). The claim is that this is not a property of
extraction but of an **untyped** extraction: rebuild the graph against a fixed
relation registry — a closed vocabulary of a few dozen types, extracted by a
model held to that schema — and the graph could reach or pass BM25.

## Why the mechanism is plausible

The two stands differ in exactly the way the claim points at.

| | RFC | MultiHop-RAG |
|---|---:|---:|
| relation types | **3** | **12 403** |
| types per hundred edges | ~0 | **49** |
| walk filterable by relation | yes | no |
| graph vs BM25 | **+17 points**, 20–1 | −10 points, 8–115 |

And the filter is not incidental on RFC — it is load-bearing. Restricting the
walk to `obsoletes`/`updates` against following every relation:

| walk | all | paired vs lexical |
|---|---:|---:|
| asserted relations only | 0.429 | 15–7 |
| every relation | 0.404 | **8–3 against** |

Unfiltered traversal lost significantly on the earlier section-level run
(0–9, p = 0.004). A walk that cannot distinguish an assertion from a mention
drags in citations, and citations are what the question is not about.

With 12 403 relation types there is nothing to filter by: `plays_for`, `team`
and `position` are three edges where a typed graph needs one, so the entity is
connected three ways and none of them is nameable in a query.

## What is already measured against the claim

**"A smarter model" is the weak half, and it has a counter-measurement.**
`kimi-k2.6` costs eleven times `gpt-oss-120b` and produced a *worse* graph on
the same conversations — evidence reachability 78.3 % / 67.6 % against 83.9 % /
76.4 %, and a slightly worse downstream score. Model strength alone moved
nothing; what it changed was the failure mode, because a reasoning model spends
its output budget on thinking and truncates.

So the two factors are not equal and must not be bundled:

- **the registry** is the live hypothesis, mechanism supported, untested;
- **the stronger model** is a second variable with one negative result already,
  and folding it in would make a positive outcome unattributable.

**BM25 is unusually strong on this corpus**, and by construction: MultiHop-RAG
questions name their outlets and entities in the question text — "as reported
by both The Verge and TechCrunch" — which hands lexical ranking the retrieval.
0.749 is a high bar that has nothing to do with how good the graph is.

**The graph's failure is completeness, not reach.** It already surfaces at
least one gold article on 97 % of questions against BM25's 99 %; it fully
answers 27 % against 40 %. It finds the right neighbourhood and does not
gather it. A cleaner relation vocabulary plausibly helps the *walk* choose
within that neighbourhood — but it is not obvious that it helps a system whose
scope is already right.

## The test

One variable: the extraction schema. Same corpus, same questions, same
protocol, same model, same cap, same controls.

1. Re-extract MultiHop-RAG with a **fixed registry of ~24 relation types**
   given in the prompt, with an explicit instruction to choose the nearest
   listed type or emit nothing — no free-form relations.
2. **Gate before scoring:** if the resulting graph still carries more than ~50
   distinct types, the prompt failed to hold the model to the schema and the
   hypothesis is untested rather than refuted. Report the count first.
3. Score the same three arms plus controls. Add a fourth arm: the walk
   **filtered** to the assertion-like subset of the registry, which is the
   RFC configuration this hypothesis is generalising from.

Cost: one extraction pass, ~**$0.50** on `gpt-oss-120b`. Every retrieval
measurement is free.

## Predictions, recorded now

- Relation types fall from 12 403 to under 50. *(If not, see the gate.)*
- The unfiltered walk improves but stays under BM25.
- The **filtered** walk is where the movement is, if there is any.
- BM25 remains ahead overall on this corpus, because the questions name their
  own evidence — a graph should not be expected to overtake lexical search on
  a benchmark built to reward it.
- The interesting outcome is therefore not "graph beats BM25" but **how much of
  the −10 point gap the registry closes**. Closing half of it would make the
  case that extraction quality, not graphs, was the problem.

## What would refute the claim

A typed graph with fewer than 50 relations, filterable, that still loses to
BM25 by roughly the same margin. That would say the deficit is not vocabulary
but something else — most likely that on redundant prose a lexical index has
already taken everything a graph could add, which is the fifth difference in
`FINDINGS.md` and the one no schema can change.

---

# Outcome — refuted, 2026-08-09

Run the same day it was written. Extraction: 608 of 609 articles,
`gpt-oss-120b`, **$0.26**. Every retrieval measurement free.

## The gate passed, decisively

| | free extraction | typed extraction |
|---|---:|---:|
| edges | 25 523 | **8 175** |
| nodes | 21 569 | **8 146** |
| **distinct relation types** | **12 417** | **25** |
| edges outside the registry | — | **1 of 8 175** |
| nodes in more than one edge | 6 353 (30 %) | 2 410 (30 %) |

The model held to a closed vocabulary when given one and told not to invent
synonyms. As an instrument the registry works exactly as intended, which is
worth knowing independently of what it did to the score.

## The score went the wrong way

816 questions, 10 articles per answer, one cap, one scorer, controls in the
same table.

| arm | recall | fully | at least one | paired vs BM25 | p |
|---|---:|---:|---:|---:|---:|
| our BM25 | **0.749** | **0.400** | 0.991 | 0–0 | — |
| our graph, free vocabulary | 0.648 | 0.268 | 0.971 | 8–115 | ~0 |
| **our graph, typed** | **0.622** | 0.262 | 0.949 | 11–123 | ~0 |
| *typed + bridge filter* | *0.748* | *0.397* | *0.991* | *1–3* | *degenerate — see below* |
| control: oracle | 1.000 | 1.000 | 1.000 | — | — |
| control: noise | 0.015 | 0.000 | 0.044 | — | — |

**Typing made it worse.** 0.622 against 0.648 free, and the gap to BM25 widened
from −10 points to −13.

**The fourth row is not a result.** Its 0.748 sits one thousandth from BM25's
0.749, which is the shape of an arm that has stopped contributing. Checked
rather than assumed: the bridge filter fires on **10 % of questions and adds
0.12 articles**, against 99 % and 4.04 for the free walk. For nine questions in
ten that arm *is* lexical search. Reported as degenerate, not as a near-tie.

| arm | questions where the walk added anything | articles added |
|---|---:|---:|
| free | 99 % | 4.04 |
| typed | 100 % | 3.94 |
| typed + bridge filter | **10 %** | **0.12** |

## Why — coverage, not precision

The prediction was that a registry would cut leaves and keep bridges. The
*share* of bridge nodes did hold, at 30 % in both graphs. But in absolute terms
bridges fell from 6 353 to 2 410, and "at least one gold article found" fell
from 0.971 to 0.949: the walk stopped reaching. A cleaner vocabulary bought
precision the walk did not need and spent coverage it did.

The filter that reversed the sign on RFC — 15–7 with it, 8–3 against without —
does not transfer. On 300 documents with three relation types, restricting to
two leaves a walk that still reaches; on 8 146 nodes with twenty-five,
restricting to twelve leaves a walk that reaches nothing.

## What survives

The falsification condition written above was: *a typed graph, filterable,
fewer than fifty relations, still losing by roughly the same margin.* That is
what happened — and it lost by more.

So the remaining explanation is the one no schema can touch, the fifth
difference in `FINDINGS.md`: **on redundant prose a lexical index has already
taken what a graph could add.** BM25 reaches 0.749 and finds at least one gold
article on 99.1 % of questions. There is no headroom for a second retrieval
path to occupy — only room to displace good candidates with worse ones, which
is what both graphs do.

**What is not refuted:** that a graph earns its place where relations are
*declared* rather than extracted. A1 stands, and A2.5 sharpens it — the problem
was never the vocabulary's tidiness. It is that a model reading prose produces
edges nobody wrote down, and a corpus that never declared its structure does
not acquire one by being asked politely.

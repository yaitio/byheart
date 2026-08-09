# How the measurements were checked

Every number in `FINDINGS.md` rests on these. They are listed with what they
returned, because a check whose result is not written down is a check nobody
ran.

## 1. Controls, on every stand, in the same table as the arms

An oracle handed the annotated evidence must reach ≈1.0; a noise arm drawing
random units must reach ≈0. Neither is an arm — together they say whether the
ruler is straight.

| stand | oracle | noise | verdict |
|---|---:|---:|---|
| A1 · RFC, section unit | 1.000 | 0.000 | pass |
| A1 · RFC, document unit | 1.000 | 0.033 | pass |
| A2 · MultiHop-RAG | 1.000 | 0.015 | pass |

## 2. Degeneracy — printed before any result is read

An arm that returns most of the corpus has selected nothing, and its score is
the lexical arm's score by arithmetic rather than by merit. This is the check
whose absence cost the most.

| graph | nodes | entities found per question | share of graph reached at one hop |
|---|---:|---:|---:|
| RFC (declared) | 300 | 1 | **4 %** |
| MultiHop-RAG, after the entry-point fix | 21 569 | 32 | **<1 %** |
| MultiHop-RAG, before the fix | 21 569 | **3 350** | **99 %** ← degenerate |
| LoCoMo (withdrawn) | **2** | 2 | **86–99 %** ← degenerate |

The LoCoMo row is why every LoCoMo graph number in this repository is void: the
extraction prompt made the speaker the subject and a dialogue has two speakers,
so the graph had two nodes and could not select anything.

## 3. Equal volume across arms

`Corpus.search(q, k)` returns up to `2k` by design — the walk is given a budget
of its own rather than the leftovers. Measured on RFC: the graph arm returned a
median of **17 units against the lexical arm's 10**. That alone reversed the
first reading of A1. Every stand now caps every arm at the same number, and the
hybrid takes a fixed reserve (7 lexical + 3 walk) rather than the remainder.

## 4. One scorer for every arm

The second reading of A1 compared a lexical arm ranked by the store (SQLite
FTS5) against a graph arm rescored by a separate in-process BM25. Two variables,
not one. After the `_rank` fix both paths rank through the store; the
comparison is now the retrieval mode alone.

## 5. Constants derived, not chosen

**`k` in `Graph.mentions`** — picked on what the walk reaches, never on a score.
Median share of a 606-article corpus reachable at one hop:

| k | 4 | 16 | **32** | 64 | 128 | 512 |
|---|---:|---:|---:|---:|---:|---:|
| corpus reached | 1 % | 6 % | **13 %** | 26 % | 61 % | 83 % |

Degeneracy begins between 64 and 128; 32 keeps a fourfold margin. On a
300-node graph the value never binds — one entity, thirteen nodes, identical at
every k.

**`share`** — byte-identical results for every value from 0.1 to 1.0 across
fifty questions, and different on all fifty below 0.02. At its default the
ceiling cuts almost nothing and the ranking decides; kept for graphs of another
shape, not as a knob.

**`hops`** — 14 % of the corpus at one hop, **70 %** at two, 92 % at three. Two
hops already degenerates, which is why one is the default.

**graphify's `--budget`** — 200, 500, 1 000 and 8 000 tokens returned the
**same first ten nodes** in the same order. Their truncation cuts from the end,
so reading the first ten is their own preference order and not an artefact of
how we called them.

## 6. Regression tests proven against the old code

A test that does not fail on the defect proves nothing. Each new test was run
against the previous implementation:

| test | old code | new code |
|---|---|---|
| a crowded word cannot flood the entry point | **200 entities — fails** | 32 — passes |
| a query of only common words does not flood either | **3 000 of 3 000 — fails** | ≤32 — passes |
| the entry point is stable across runs | — | passes |
| the walk ranks on corpus statistics, not its own pool | **fails** | passes |
| the graph still adds something on a large corpus | — | passes |
| the walk gets its own budget, not the leftovers | — | passes |

One test was **written and deleted**: an assertion that the walk narrows
reachability below half the graph. On a synthetic corpus the old code reaches
7 %, so it would have passed on the very defect it was written to catch —
reachability depends on how densely a corpus interconnects, and that cannot be
faked. A test that green-lights broken code is worse than no test; a comment
stands in its place.

Suite: **148 tests**, including four that exercise a 6 000-node graph. Before
today the largest graph in any test was a handful of nodes, which is why a
threshold that fails at scale stayed invisible through a green suite.

## 7. The competitor was checked, not assumed

- Their `openai` backend honours `OPENAI_BASE_URL`, so it was pointed at the
  same model our extraction used — verified on one article before spending.
- `source_location` is null on prose but `source_file` is set on every node and
  edge, and the query output prints `[src=…]`; provenance therefore survives at
  article granularity, which is the unit the benchmark grades.
- Batching was checked rather than trusted: one article yields 15 nodes, three
  yield 43 — no loss at that size. Their known failure at 29 files was avoided
  by building one at a time and merging.
- For the published comparison they were handed **our** edge set, so no
  extraction difference could enter the result.

## 8. Numbers recomputed from raw

`raw/a1_rows.jsonl` and `raw/a2_rows.jsonl` hold one row per arm per question —
what was retrieved, what the gold was, what overlapped. `raw/tables.md` is
derived from those rows by `stands/dump_raw.py`, not printed beside them. This
project has already reported 0.878 where the raw held 0.798.

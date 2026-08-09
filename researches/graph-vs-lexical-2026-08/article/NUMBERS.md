# Every number in the piece, and where it comes from

For anyone who wants to check rather than trust. Each row names the claim as it
appears in the article, the value, and the file it is computed from. Tables are
recomputed from per-question rows by `../stands/dump_raw.py` and
`../stands/dump_extractors.py`; figures are generated from the same rows by
`../stands/figures.py`.

## Section 2 — RFC, relations declared

| claim | value | source |
|---|---|---|
| graph beats BM25 | 0.897 vs 0.726 | `raw/a1_rows.jsonl`, `raw/tables.md` |
| paired, sign test | 20–1, p ≈ 2·10⁻⁵ | same |
| multi-hop class | 0.941 vs 0.782 | `raw/a1_three_engines.md` |
| controls | oracle 1.000, noise 0.033 | `raw/tables.md` |
| edges, nodes, cost | 2 577 · 300 · $0 | `inputs/rfc.graph.jsonl`, `inputs/MANIFEST.md` |
| questions | 133, `local` excluded | `stands/stand_a1.py` |

## Section 3 — MultiHop-RAG, relations extracted

| claim | value | source |
|---|---|---|
| BM25 vs graph | 0.749 vs 0.648 | `raw/a2_extractors_rows.jsonl`, `raw/extractors.md` |
| paired | 8–115, p ≈ 10⁻²⁴ | same |
| BM25 reaches at least one gold | 99.1 % | same |
| whole answers | 40.0 % vs 26.8 % | same |
| graph reaches at least one gold | 97.1 % | same |
| corpus, edges, cost | 609 articles · 25 523 · $0.78 | `inputs/mhrag_edges.jsonl`, `inputs/mhrag_extract.log` |

## Section 4 — method

| claim | value | source |
|---|---|---|
| graph arm returned 17 units against 10 | median 17 | measured in-session; the fix is in `stands/stand_a1.py` |
| local vs corpus-wide idf | 0.426 vs 0.515 | `FINDINGS.md`, "the rescoring used the wrong idf basis" |
| the two-node graph | 2 nodes, 86–99 % scope | `VERIFICATION.md` §2, `raw/withdrawn/locomo_edges*.jsonl` |
| four readings of one stand | 17–0 · 6–15 · 15–7 · 20–1 | `raw/withdrawn/early_readings.md`, `raw/a1_traversal.md` |
| reach curve, entry-point cap | 1 · 6 · 13 · 26 · 61 · 83 % | `VERIFICATION.md` §5, figure 7 |
| suite | 148 tests, four on a 6 000-node graph | `../../tests/test_graph.py`, `test_corpus.py` |

## Section 5 — typed vocabulary

| claim | value | source |
|---|---|---|
| relation types | 12 417 → 25 | `inputs/mhrag_edges_typed.jsonl` |
| violations of the registry | 1 of 8 175 | same, checked against `stands/extract_mhrag_typed.py` |
| recall | 0.622 vs 0.648 | `raw/extractors.md` |
| edges, bridge nodes | 25 523 → 8 175 · 6 353 → 2 410 | `HYPOTHESIS.md` outcome |
| at least one gold found | 97.1 % → 94.9 % | `raw/extractors.md` |
| bridge filter fires | 10 % of questions, +0.12 articles | `raw/a25_contribution.txt` |

## Section 6 — the other engine

| claim | value | source |
|---|---|---|
| identical edges, two walks (news) | 0.648 vs 0.291 | `raw/a2_three_engines.md`, `raw/a2_rows.jsonl` |
| identical edges, two walks (RFC) | 0.897 vs 0.185 | `raw/a1_three_engines.md` |
| whole answers | 26.8 % vs 2.8 % | `raw/final_table.md` |
| their walk reaches nothing | 32.8 % of questions | `raw/final_table.md` ("at least one" 0.672) |
| their BFS floods on prose | 281 of 300 nodes from one RFC | measured in-session, `stands/three_engines_rfc.py` |
| their extraction, abandoned | 239 of 609 articles | `raw/graphify_mhrag_build.log` |

## Section 7 — extractors

| claim | value | source |
|---|---|---|
| four extractions, cost and recall | see table | `raw/extractors.md`, `raw/final_table.md` |
| luna: whole answers, paired | 34.4 %, 45–90 | `raw/a2_extractors_rows.jsonl` |
| terra nodes vs gpt-oss | 26 393 vs 21 569 | `raw/extractors.md` |
| terra invented locators | 0 of 26 924 | `inputs/mhrag_terra.log` |
| relation types by model | 12 443 · 10 649 · 10 270 | `inputs/*_edges*.jsonl` |
| billed vs price-list cost | ~2× understated | `usage.cost` per call in every `inputs/*_edges*.jsonl` |

## Section 8 — entity naming

| claim | value | source |
|---|---|---|
| questions BM25 leaves incomplete | 490 of 816 | `raw/entity_naming.txt` |
| connecting entity spelled identically | 476 — 98.6 % | same, `stands/entity_naming.py` |
| spelled differently | 0 | same |
| normalisation moves the share | 93.4 % → 93.5 % | measured in-session, same script |

## Section 9 — fan-out

| claim | value | source |
|---|---|---|
| RFC walk reaches | 2 nodes of 300 | `VERIFICATION.md` §2 |
| news walk reaches | 77 articles of 606 | same |
| recipe reproduces it | 83 of 607 | `stands/decide.py` self-check |

## Section 10 — the recipe

Reproduces the study's own numbers to a tenth of a point: 99.1 %, 40.0 %,
13.7 % of the corpus. Thresholds 3 % and 8 % rest on two corpora with nothing
between them — stated as a limit in `RECIPE.md`, not smoothed over.

## Claims deliberately absent

- No comparison against any published figure of any competitor. graphify does
  not ship the gold key-fact sets its grading depends on; mem0 publishes a
  score and no protocol. Their figures for each other differ by 3.4× on the
  same benchmark. Only numbers produced here are used.
- No dialogue result. The LoCoMo measurements are withdrawn — the graph had two
  nodes — and are kept in `raw/withdrawn/` as the record, not as evidence.
- No answer-quality metric. Everything here is recall of annotated evidence.

# Final table — every engine and every extractor, one protocol

MultiHop-RAG · 816 inference questions · unit is the article · 10 per
answer for every arm · recomputed from `a2_extractors_rows.jsonl` and
`a2_rows.jsonl`.

Two things vary and are named separately: **who built the graph** (the
extractor and whether its relation vocabulary was free or fixed) and
**who walks it** (byheart's traversal or graphify's). The graphify row
uses byheart's own edges, so nothing there is attributable to extraction.

| engine | extractor | vocabulary | edges | nodes | build cost | recall | fully | at least one | paired vs BM25 | p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lexical, no graph | — | — | — | — | **$0** | 0.749 | 0.400 | 0.991 | 0–0 | 1.0000 |
| byheart walk | gpt-oss-120b | free | 25523 | 21569 | $0.78 | 0.648 | 0.268 | 0.971 | 8–115 | 0.0000 |
| byheart walk | gpt-oss-120b | typed, 25 relations | 8175 | 8146 | $0.52 | 0.622 | 0.262 | 0.949 | 11–123 | 0.0000 |
| byheart walk | gpt-5.6-luna | free | 31054 | 31658 | $1.18 | 0.685 | 0.344 | 0.961 | 45–90 | 0.0001 |
| byheart walk | gpt-5.6-terra | free | 27031 | 26393 | $9.00 | 0.645 | 0.273 | 0.963 | 24–127 | 0.0000 |
| **graphify** BFS d=2 | gpt-oss-120b | free | 25523 | 21569 | $0.78 | 0.291 | 0.028 | 0.672 | 3–306 | 0.0000 |
| — | — | — | — | — | — | 1.000 | 1.000 | 1.000 | 490–0 | 0.0000 |
| — | — | — | — | — | — | 0.015 | 0.000 | 0.044 | 0–326 | 0.0000 |

graphify's own extraction of this corpus was started and abandoned at
239 of 609 articles; the row above therefore measures their traversal, not
their pipeline. Their engine targets code graphs — sparse and directional —
and its output is built to be handed to a model whole rather than cut to ten.

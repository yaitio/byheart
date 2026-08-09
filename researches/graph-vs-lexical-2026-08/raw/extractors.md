# Extractor variants — recomputed from the raw rows

MultiHop-RAG · 816 inference questions · unit is the article · 10 per answer. Every arm walks a graph built from the same 609 articles by a different model; the only variable is the extractor.

| arm | articles | edges | nodes | cost | recall | fully | at least one | paired vs BM25 | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| our BM25 | — | — | — | — | 0.749 | 0.400 | 0.991 | 0–0 | 1.0000 |
| graph · gpt-oss-120b free | 608 | 25523 | 21569 | $0.78 | 0.648 | 0.268 | 0.971 | 8–115 | 0.0000 |
| graph · gpt-oss-120b typed | 608 | 8175 | 8146 | $0.52 | 0.622 | 0.262 | 0.949 | 11–123 | 0.0000 |
| graph · gpt-5.6-luna | 606 | 31054 | 31658 | $1.18 | 0.685 | 0.344 | 0.961 | 45–90 | 0.0001 |
| graph · gpt-5.6-terra | 609 | 27031 | 26393 | $9.00 | 0.645 | 0.273 | 0.963 | 24–127 | 0.0000 |
| · control: oracle | — | — | — | — | 1.000 | 1.000 | 1.000 | 490–0 | 0.0000 |
| · control: noise | — | — | — | — | 0.015 | 0.000 | 0.044 | 0–326 | 0.0000 |

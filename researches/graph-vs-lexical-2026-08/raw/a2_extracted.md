# A2 — traversal on a graph a model extracted

MultiHop-RAG · 816 inference questions · every arm returns 10 articles · hybrid reserves 3

| arm | recall | fully answered | paired vs lexical | p |
|---|---:|---:|---:|---:|
| lexical (BM25) | 0.748 | 0.396 | 0–0 | 1.0000 |
| GRAPH (walk) | 0.460 | 0.129 | 5–223 | 0.0000 |
| hybrid (7+3) | 0.690 | 0.320 | 10–72 | 0.0000 |
| · control: oracle | 1.000 | 1.000 | 493–0 | 0.0000 |
| · control: noise | 0.015 | 0.000 | 0–323 | 0.0000 |

Controls: oracle 1.000, noise 0.015 — pass.
Graph: 25523 edges, 21569 nodes, 606/609 articles reached by an edge.

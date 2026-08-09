# A1 — traversal on a graph with exact edges

RFC · 133 questions · every arm returns 10 units · hybrid reserves 3 for the walk

| arm | multihop | aggregate | all | paired vs lexical | p |
|---|---:|---:|---:|---:|---:|
| lexical (BM25) | 0.386 | 0.273 | 0.359 | 0–0 | 1.0000 |
| GRAPH, asserted relations | 0.465 | 0.312 | 0.429 | 15–7 | 0.1338 |
| GRAPH, every relation | 0.436 | 0.305 | 0.404 | 8–3 | 0.2266 |
| hybrid (7+3) | 0.396 | 0.305 | 0.374 | 7–7 | 1.0000 |
| · control: oracle | 1.000 | 1.000 | 1.000 | 88–0 | 0.0000 |
| · control: noise | 0.000 | 0.000 | 0.000 | 0–45 | 0.0000 |

Controls: oracle 1.000, noise 0.000 — pass.
Graph shape: 2577 edges, 300 nodes.

# A2 — three engines on MultiHop-RAG

816 inference questions · unit is the article · 10 per answer.
Both graph arms traverse **the same 25 523 edges**, extracted once by
`gpt-oss-120b` for $0.44. The only variable is the engine.

| engine | recall | fully answered | paired vs BM25 | p |
|---|---:|---:|---:|---:|
| our BM25 | 0.749 | 0.400 | 0–0 | 1.0000 |
| our graph | 0.648 | 0.268 | 8–115 | 0.0000 |
| graphify on our edges | 0.291 | 0.028 | 3–306 | 0.0000 |
| · control: oracle | 1.000 | 1.000 | 490–0 | 0.0000 |
| · control: noise | 0.015 | 0.000 | 0–326 | 0.0000 |

Controls: oracle 1.000, noise 0.015.

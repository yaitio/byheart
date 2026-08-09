# A1 — three engines on RFC

133 questions · unit is the document · 10 per answer.
Both graph arms traverse **the same 2 577 declared edges**, taken free from RFC headers —
no model was called for either. The only variable is the engine.

| engine | multihop | aggregate | all | paired vs BM25 | p |
|---|---:|---:|---:|---:|---:|
| our BM25 | 0.782 | 0.547 | 0.726 | 0–0 | 1.0000 |
| our graph (declared edges) | 0.941 | 0.758 | 0.897 | 20–1 | 0.0000 |
| graphify on our edges | 0.178 | 0.206 | 0.185 | 4–80 | 0.0000 |
| graphify, asserted only | 0.099 | 0.203 | 0.124 | 5–88 | 0.0000 |
| · control: oracle | 1.000 | 1.000 | 1.000 | 39–0 | 0.0000 |
| · control: noise | 0.040 | 0.010 | 0.033 | 1–91 | 0.0000 |

Controls: oracle 1.000, noise 0.033.

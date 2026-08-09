# Tables recomputed from the raw rows

## A1 · RFC · declared edges · unit is the document

| arm | recall | fully | at least one | paired vs base | p |
|---|---:|---:|---:|---:|---:|
| our BM25 | 0.726 | 0.707 | 0.752 | 0–0 | 1.0000 |
| our graph | 0.897 | 0.850 | 0.940 | 20–1 | 0.0000 |
| control: oracle | 1.000 | 1.000 | 1.000 | 39–0 | 0.0000 |
| control: noise | 0.033 | 0.030 | 0.038 | 1–91 | 0.0000 |
| graphify on our edges | 0.185 | 0.135 | 0.248 | 4–80 | 0.0000 |

## A2 · MultiHop-RAG · extracted edges · unit is the article

| arm | recall | fully | at least one | paired vs base | p |
|---|---:|---:|---:|---:|---:|
| our BM25 | 0.749 | 0.400 | 0.991 | 0–0 | 1.0000 |
| our graph | 0.648 | 0.268 | 0.971 | 8–115 | 0.0000 |
| control: oracle | 1.000 | 1.000 | 1.000 | 490–0 | 0.0000 |
| control: noise | 0.017 | 0.000 | 0.054 | 0–326 | 0.0000 |
| graphify on our edges | 0.291 | 0.028 | 0.672 | 3–306 | 0.0000 |

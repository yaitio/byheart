# Inputs

What the measurements were run on. Both graphs are here in full; the corpora
themselves are not redistributed (see `eval/data/README.md` for their sources).

## RFC graph — declared, no model call

`rfc.graph.jsonl` · **2 577 edges over 300 nodes**, parsed from `Obsoletes:`
and `Updates:` headers plus explicit citations. Three relation types, of which
two are assertions and one (`cites`) is a mention. Cost **$0**.

## MultiHop-RAG graph — extracted by a model

`mhrag_edges.jsonl` · **25614 edges over 21710 nodes**, from
608 of 609 articles (three failed on truncated provider responses).
Extractor `openai/gpt-oss-120b`, one call per article, resumable.

| | |
|---|---:|
| tokens in | 1.69 M |
| tokens out | 2.23 M |
| **cost** | **$0.45** |
| edges per article | 42 |
| **distinct relation types** | **12443** — 49 per hundred edges |
| nodes appearing in more than one article | 6420 (30%) |
| locators dropped as unattributable | ~1.5 % |

The relation count is the number to keep in view: **every second edge coins a
new relation type**, so the walk cannot be filtered by relation the way the RFC
walk filters on `obsoletes`/`updates` — and that filter is what made the RFC
result possible. `plays_for`, `team` and `position` are three edges where a
typed graph needs one.

`mhrag_extract.log` is the build log, including the failures and the rate.

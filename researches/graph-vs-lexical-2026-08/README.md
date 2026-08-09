# Graph against lexical search — 2026-08-09

Does byheart's graph retrieve better than its BM25, and if so, when?

**Answer: when the corpus declares relations that lead somewhere in particular** — and the engine that
walks the graph matters far more than the model that built it. On 300 RFCs, whose
`Obsoletes:` / `Updates:` headers give a graph for free, the graph beats
lexical search by 17 points (0.897 against 0.726, paired 20–1, p≈2·10⁻⁵). On
609 news articles, whose edges a model had to extract, it loses by 10
(0.648 against 0.749, 8–115). Same code, same protocol, same metric — the
variable is where the edges came from.

## Read in this order

| file | what it is |
|---|---|
| **`FINDINGS.md`** | the result, why code suits a graph and prose does not, and the three defects found in our own code along the way |
| **`VERIFICATION.md`** | every check that stands behind the numbers, with what it returned |
| **`HYPOTHESIS.md`** | recorded before running: a typed relation registry might close the gap on extracted edges — **run the same day and refuted**, it widened the gap from −10 to −13 |
| `inputs/MANIFEST.md` | the two graphs the measurements ran on, with their cost |
| `raw/tables.md`, `raw/extractors.md` | the tables, recomputed from the per-question rows |
| `raw/*_rows.jsonl` | one row per arm per question — what was retrieved, what the gold was, what overlapped |
| **`HYPOTHESIS-2.md`** | recorded before running: a stronger extractor might close the gap — **partly upheld**: `gpt-5.6-luna` moves recall 0.648 → 0.685 and whole answers 0.268 → 0.344 at 2.6× the cost, and refutes the structural gate this study set for it. A second run at `gpt-5.6-terra` ($9.00, eight times luna) scores **worse** — price does not buy graph quality |
| **`raw/final_table.md`** | every engine and every extractor in one table, with build cost |
| `stands/` | every script, as run |

## The short version of what went wrong

Four readings of the same stand in one day — graph wins 17–0, graph loses
6–15, graph wins 15–7, graph wins 20–1 — and only the last holds equal volume,
one scorer, corpus-wide ranking and passing controls at the same time. Three
defects were in our code, not in the idea of a graph: an entry-point threshold
that stopped discriminating as the vocabulary grew, a rescoring pass that
recomputed idf over the walk's own neighbourhood, and an eval harness that
re-implemented the library and built a graph with two nodes.

The lesson is not about graphs. **Before comparing two runs, write both
configurations down and list what differs.** Three of the four readings failed
that test, and each failure looked like a result.

## Cost

**$11.48** in total, of which $9.00 went on the most expensive extractor and
bought the second-worst graph. Every retrieval measurement was free; what the study actually cost was
a day spent reading numbers produced by our own broken code.

## Running any of this elsewhere

Two paths are not the repository's to know. Both default to where they sit on
the machine this was measured on, and both are overridable:

```bash
export BYHEART_ENV_FILE=/path/to/.env        # holds OPENROUTER_API_KEY
export GRAPHIFY_BIN=/path/to/graphify        # only for the competitor arms
```

Corpora are not redistributed — `eval/data/README.md` says where they come
from. Extracted edge logs are gitignored and rebuilt by
`stands/extract_*.py`; the manifest lists what each cost.

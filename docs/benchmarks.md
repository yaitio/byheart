# Benchmarks

Every number quoted anywhere in this repository, where it came from, and how to
reproduce it. Raw traces — including every model answer and every judge verdict
— are in `eval/results/`.

---

## Headline

| | | bench |
|---|---|---|
| LoCoMo J-score, Mem0's rubric and prompt | **87.3 %** ± 1.7 (n = 385) | `run_steps.py` |
| — Mem0's published figure | 92.5 % | their paper |
| vs. flat-index RAG, conversation questions | **+13.3 pp** (2.7 σ) | `run_vs_rag.py` |
| vs. flat-index RAG, all mixed questions | **+6.1 pp** (2.1 σ) | `run_vs_rag.py` |
| unanswerable questions, honest refusals | **99 / 100** | `run_universal.py` |
| per-turn cost, warm cache, live calls | **740 effective tokens** | `run_rule3.py` |

We are **five points behind Mem0, and the gap is real** — 2.8 σ, not noise.
That is the price of never extracting. The threefold running-cost advantage is
the price extraction keeps charging them: two model calls per ingested
exchange, and a per-query context no cache can hold.

---

## Running them

```bash
pip install -e . pytest
export ANTHROPIC_API_KEY=...           # answers on Haiku, verdicts on Sonnet
python eval/run_smoke.py               # 15 checks, ~$0.10, start here
python eval/run_steps.py               # J-score, stepped, ~$0.30 per 5 %
```

Corpora are not committed — half a gigabyte between them. `eval/data/README.md`
says where each comes from and how to fetch it.

---

## The protocol

Roughly 1 800 model calls were wasted before this was written down. None of the
losses were statistical; all were operational. `eval/bench.py` now holds the
rules, one line each at the call site:

- **preflight** — one trivial call per model before the batch. A dead key costs
  two calls to discover instead of two hundred.
- **estimate with a cap**, priced per leg. Charging the judge at the answering
  model's context size overstates a bill by double, and an estimate that cries
  wolf gets its cap raised out of habit.
- **a lock** — benches share a rate limit, so a second one does not run twice
  as fast, it makes both fail.
- **every result to disk before the next starts.** A run held 1 400 verdicts in
  memory and was killed at 45 % — all of it lost.
- **abort after ten consecutive failures.** That is a breakage, not data.
- **a report that refuses** — no total from nothing, no weighting of cells
  thinner than thirty, a loud warning above 2 % losses.

And one rule that is not code: **ask what sample answers the question before
choosing one.** Separating our rate from a published 92.5 needs about fifty
questions. Two full-coverage runs were launched and killed having answered
nothing the first 5 % would not have.

### Stepping and stopping

`run_steps.py` walks the corpus in 5 % slices, stratified so that *every*
prefix carries the corpus's own category mix (verified: max deviation 0.5 pp).
After each slice it prints two criteria, computed the same way every time and
therefore not computable after seeing the answer:

```
decided    the interval no longer contains the claim being tested against
settled    the estimate moved less than its own standard error, twice running
```

Comparisons are **paired** — the same questions under both configurations —
because a five-point effect needs ~139 questions paired against ~462 as two
independent runs.

---

## What each number rests on

### Retrieval unit

`run_locomo`-family benches, scored without a judge: did the turns annotated as
holding the answer arrive?

| unit | evidence recall |
|---|---|
| topic-aligned run | 0.844 |
| arbitrary run | 0.823 |
| whole session | 0.780 |
| single turn | 0.723 |

### Segmentation

`run_steps.py` with `free: true`, paired on 385 questions:

| boundaries | J-score |
|---|---|
| LLM segmenter | 87.8 % |
| character counter | 87.3 % |

Paired difference −0.5 pp, 0.3 σ, interval −3.7 to +2.6; the sign wandered
(+0.6 → −2.3 → −0.5) as coverage grew, which is what noise does. The segmenter
cost about twenty model calls per conversation and was removed.

### Rule 3 and the cache

`run_rule3.py`, live calls, provider's own counters. See
[prompt-cache.md](prompt-cache.md).

### Relative dates

`run_steps.py` with `resolve_time` on and off, paired, 385 questions: +3.9 pp
overall (3.0 σ), time-anchored questions +11.2 pp, other categories unmoved.

### External sources

`run_universal.py` and `run_vs_rag.py`, with MultiHop-RAG (609 news articles,
6 330 passages) beside a LoCoMo conversation. See
[external-sources.md](external-sources.md).

### Budget

`run_steps.py` at 10 000 / 15 000 / 20 000 characters: **no effect**. The three
points do not form a curve — 89.0 → 84.4 → 87.0, largest deviation 2.1 σ. The
operating point of 10 000 is the cheapest of a set that is statistically
indistinguishable, not a peak.

Evidence recall *does* rise with budget (0.612 at 3 000, 0.832 at 10 000), so
recall and correctness decouple: the extra material retrieved is also extra
material to be distracted by.

---

## Limits

- **One model pair.** Haiku answering, Sonnet judging. Nothing here shows the
  results transfer.
- **385 of 1 536 LoCoMo questions**, stepped with pre-registered stopping
  rules. LongMemEval was measured for retrieval recall only — answer
  correctness on it was never measured at all.
- **Ingest is free now, but was not when the benchmarks ran.** Boundaries came
  from a cached file that cost about twenty model calls per conversation. The
  character counter that replaced it measured equal (above), so the current
  configuration is free — but the number was produced by the paid one.
- **Containment is not a usable metric here** and is reported alongside the
  judge only as a check. Short gold answers produce false positives:
  `"no"` matches inside `"do not contain"`, and `"Amazon"` matches inside a
  refusal that happens to mention Amazon. Judge and containment disagreed on
  51 % of a 452-question run, and inspection put the judge right.
- **The cache economics assume an active conversation.** The provider cache
  refreshes on read but expires in minutes of silence. This is the largest
  unmeasured risk in the design.

---

## Things that were built, measured, and refuted

Kept out of the package. Each was killed by a number, not an opinion.

| | why |
|---|---|
| dense / hybrid retrieval | cosine 0.745 vs BM25 0.832; hybrid nets zero |
| LLM topic segmentation | −0.5 pp against a character counter, 0.3 σ |
| reserved recency slot | +0.8 pp for removing it, and one less constant |
| absolute similarity floor | admitted foreign material on 45 % of questions |
| order-preserving folded view | equal to plain selection, ten times the code |
| episode linking across a conversation | cosine 0.54 ± 0.10, no separating gap |
| deterministic segmentation by divergence | boundary F1 below chance |

Five further claims made during development were refuted by measurement: that
BM25 collapses on paraphrase (it degrades, 0.93 → 0.73, and a dense retriever
scored the same 0.729 there); that a conversation-shaped prompt explained a
ten-point loss on external questions (a neutral prompt was worse on both
sides); that the ten-point loss existed at all (the ceiling it was measured
against had changed two things at once — measured cleanly, the conversation's
presence costs nothing); that a reweighted projection from a small sample would
hold (88.8 % projected, 81.6 % actual); and that the memory could not update
stale facts (it does, at read time, 92 % correct).

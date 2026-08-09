# Test plan — what we measure, and what each measurement decides

Two goals. Every test below serves exactly one of them. A test that serves
neither is out of scope, however interesting.

**Goal A — does the graph earn its place in the library?** Decides what ships.
The comparison is byheart against itself: same questions, same judge, same
budget, same corpus, one variable — the retrieval mode. This is the only
design where the answer is attributable.

**Goal B — how does byheart stand against mem0 and graphify on the same
tasks?** Decides what we publish. Whole stacks are compared, so no single
difference is attributable; results are stated as "this build against that
build", never as "graph against search".

---

## Controls — these gate everything

Nothing below is reported until both hold on the stand it is reported for.

| id | control | must produce |
|---|---|---|
| C1 | oracle: fed the annotated evidence directly | ≈ 1.0 |
| C2 | noise: fed random passages | ≈ 0 |

A stand where the oracle does not reach ≈1.0 has a broken metric, not a
losing system.

---

## How a stand is chosen — the rule, applied in this order

Stated once so the assignment stops moving. Every row below is determined by
it; no row is a preference.

0. **The stand must exercise the layer the feature belongs to.** The graph is
   the backing for `external=` — a knowledge corpus. Its home is therefore a
   document corpus, *not* a dialogue. Every graph result so far was measured on
   LoCoMo, which is the dialogue layer. That is the wrong room, and it is the
   likeliest explanation of the null.
1. **The stand must carry the annotation the question needs** — otherwise we
   author the ground truth and then grade ourselves against it.
2. **Among the rest, prefer what is already on disk** — a download is a new
   unknown and a new argument about its shape.
3. **For positioning only, prefer what the competitors publish on.**

## Goal A — does the graph earn its place

| id | question | stand | n | why this stand and no other |
|---|---|---|---:|---|
| **A1** | can we traverse a *correct* graph at all? | **RFC**, edges declared in `Obsoletes:` headers | — | rule 1: the only corpus we hold whose edges are exact by construction, no model involved. rule 2: on disk. (MetaQA would also serve; it needs a download and adds nothing.) |
| **A2** | does the graph beat search where linking is required? | **MultiHop-RAG, inference** | 816 | rule 0: a document corpus, the layer the graph serves. rule 1: 3 distinct articles per question, annotated. rule 2: on disk |
| **A3** | does it handle a fact that changed? | **LongMemEval-S, knowledge-update** | 78 | rule 1: the only public set anywhere that annotates supersession — nothing else can test retraction |
| **A4** | what does the graph cost in false confidence? | **MultiHop-RAG, null** | 301 | rule 1: the only unanswerable set on disk. Shares one build with A2 — two tests, one ingest |

| **A5** | which extractor should we recommend? | *conditional on A2* | — | not a study of its own: the free byproducts below already rank extractors, because evidence reachability is the hard ceiling on everything downstream. What is missing is proof that the proxy predicts the outcome — two points agree in sign and almost nothing in size. A2 run over two graphs instead of one settles it for ~$1 of extra extraction. Only live if A2 is positive; and the deliverable is the measuring script, not a table of models, because a published model ranking is stale within a quarter |

Arms for A1–A4 are always the same three: **byheart RAG · GRAPH · hybrid.**
Metric is always the same: **answer accuracy, one judge.** Everything is held
fixed except the retrieval mode.

**A1 gates A2–A4.** Without it, a negative result means either "the edges are
wrong" or "the traversal is wrong", and the two call for opposite responses.

**LoCoMo category 1 is not on this list.** It was measured (recall 0.417 for
all three modes, two extractors) and it stays on record as an existing data
point — but by rule 0 it was the wrong layer, so it cannot decide the question
it was run for.

**Predictions, recorded before the runs.** The graph wins A2, A3, A4 — most
clearly A4, which is what retraction and tombstones were built for. The graph
*loses* A5: an edge traversed is an edge believed. A2 already contradicts this
on recall (0.417 for all three modes) — if answer accuracy agrees, the graph is
closed for dialogue, and that is a result.

---

## Goal B — how we stand against them

| id | question | stand | arms | metric | under test | status |
|---|---|---|---|---|---|---|
| **B0** | are our numbers comparable to theirs *at all*? | LoCoMo | our BM25 vs their published BM25 (0.362) | recall@10 | the two harnesses | not done — **costs nothing** |
| **B1** | five systems, one fully specified harness | LoCoMo | byheart ×3 · graphify · mem0 | answer accuracy + recall@10 + build cost | whole stacks | recall done for 4 of 5 |
| **B2** | same on their second stand | LongMemEval-S, n=50 | byheart ×3 · graphify | same | whole stacks | not done |

**B0 gates B1–B2.** Their BM25 scores 0.362; the same algorithm scores
0.577–0.679 here. Until that is explained, no number of ours can be placed
beside a number of theirs, at any budget.

**mem0 is excluded from B2 by measurement, not by choice.** Two model calls
per turn, 17 s/turn measured, no request timeout available in the library —
LongMemEval's haystacks would take over a hundred hours. That is reported as a
cost result, not as a missing cell.

**Neither competitor's published number enters any table.** graphify does not
ship the gold key-fact sets its grading depends on; mem0 publishes no protocol
at all — no judge, no answering model, no top-k, no aggregation rule. Their
figures for each other differ by 3.4× on the same benchmark. Only numbers
produced here are used.

---

## Free byproducts — computed from files each run already writes

Not steps, not budgeted, but recorded every time so they cannot vanish again.

| quantity | what it catches | current |
|---|---|---|
| source coverage | how much of the corpus reached any edge | 76–84 % |
| evidence reachability ceiling | the hard cap on everything downstream | 67.6–83.9 % |
| relation vocabulary size | `works_at` / `employed_by` / `job_is` as one edge or three | not counted |
| component count, contradicting edges | whether the graph is one object or confetti | not counted |

## Owned by us and still untested

| capability | why it matters | what it needs |
|---|---|---|
| **alias merging** (union-find, our code) | decides whether "Sam" and "Sam Bankman-Fried" are one node — the graph stands or crumbles on it | a labelled alias set; none on disk, so either download one or annotate a small set here. Dropping it was an error: rule 2 does not apply when rule 1 finds no annotation anywhere |
| **locator guarantee** | no edge with a non-existent locator survives | a unit test in `tests/`, not a benchmark — the mechanism is binary, the *rate* belongs to the model |

## Out of scope, and why

| dropped | reason |
|---|---|
| extractor bake-off across N models | serves Goal A only if A2–A4 come out positive; 11× price difference already moved nothing downstream (0.585 vs 0.572) |
| DocRED, TACRED, SciERC | measure the extraction model, not this library; the number moves when the model changes |
| supermemory | admitted only if byheart wins B1 on both metrics |
| global sensemaking (GraphRAG's own claim) | no standard stand exists |
| MultiHop-RAG as a cross-session stand | it has no episodes; imposing them means grading our own construction |

---

## Order and cost

| step | cost | why here |
|---|---:|---|
| B0 — BM25 anchor | **$0** | decides whether Goal B is possible at all |
| A1 — traversal on the RFC graph | **$0** | decides whether Goal A's results are interpretable |
| A2 — linking, MultiHop-RAG inference | **~$1.3** | the decisive cell for the whole graph programme |
| A4 — abstention, MultiHop-RAG null | **~$0.2** | same ingest as A2 |
| A3 — changed fact, LongMemEval | ~$3 | |

Goal A is cheap because it does not need an expensive model. Kimi K2.6 is
required only by Goal B, where graphify's "one model for every LLM role" makes
the choice part of the comparison. Inside Goal A the answering model merely has
to be *the same across arms*. Pricing A2 at $8 was that requirement carried
across by mistake: on `gpt-oss-120b` extraction over 1.69M corpus tokens is
$0.9, 2 448 answering calls are $0.33, and grading is near-free because
inference answers are entities (median 11 characters, zero yes/no in 816) and
match as normalised strings.
| B1 — five systems, LoCoMo | ~$28 | only if B0 passes |
| B2 — LongMemEval-S | ~$17 | only if B1 leaves something open |

The two free steps are first because each can invalidate everything after it.

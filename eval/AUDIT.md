# Harness audit — 2026-08-09

A read-across of `eval/` (≈7 000 lines, 35 scripts) and `tests/` after a
degenerate graph arm was found to have produced weeks of reported numbers.
Ordered by what each defect costs, not by where it lives.

## Register

| # | severity | **where** | in one line | what it is and what it cost |
|---|---|---|---|---|
| A1 | **critical** | harness — `eval/extract_locomo.py` prompt | LoCoMo graph has 2 nodes | Extraction prompt makes the speaker the subject; a dialogue has two. Scope 86–99 % of the pool across 2 conversations × 2 extractors. Every LoCoMo graph/hybrid number is void, including $1.25 spent comparing two degenerate graphs |
| A2 | **critical** | harness — `eval/run_locomo.py` | eval re-implements the walk | `run_locomo.py:arm_graph` does its own entity lookup with **no ceiling at all**; never calls the library, so no test covers it and the library fix does not reach it |
| A3 | **critical** | **library** — `yait_byheart/graph.py` (fixed) + **tests** | threshold scaled with vocabulary | `Graph.mentions`: `ceiling = len(nodes) × share` — 30 at 300 nodes, 2 144 at 21 441, so a word matching 2 000 names passed as "distinguishing". Fixed 2026-08-09; **no test yet uses a graph big enough to catch it** |
| A4 | **critical** | harness — `eval/mem0_locomo.py` | mem0 harness cannot start | `mem0_locomo.py` passes `request_timeout` into mem0's LLM config; `BaseLlmConfig` rejects it and the process dies on the first call. Verified against installed 2.0.17 |
| B1 | high | harness — two scripts | two retrieval units, one metric | `run_locomo.py` ranks segments at K=10, `graphify_locomo.py` ranks turns at CAP=30 — the same RAG arm scores **0.785** and **0.585**. Both have been quoted side by side |
| B2 | high | harness — absent everywhere | degeneracy is never checked | Coverage, reachability and drop rate are computed; **node count and scope fraction are not** — the two that catch A1 in one line. `TESTPLAN.md` lists component count as a free byproduct; no script computes it |
| B3 | high | harness only — **library is correct** | hybrid cannot show a gain | `arm_hybrid` takes the lexical top-K then fills from the graph, but lexical already returns K. A hybrid identical to its base is arithmetic, not evidence of "no gain" |
| C1 | medium | harness — 5 scripts | five `.env` parsers | Hand-written in `extract_locomo`, `extract_mhrag`, `graphify_locomo`, `mem0_locomo`, `summarise`; none strips `export ` — the same class that once produced a key two characters too long and cost 30 simulations |
| C2 | medium | harness — 8 scripts | library logic copied 8× | `segments`, `turns_of`, `rank`, `recall` re-declared across scripts. Two `rank()` differ by an empty-pool guard; four `recall()` agree today with nothing keeping them so |
| C3 | medium | harness — 2 scripts | two judges | `run_jscore.py` and `run_jscore_full.py` are near-duplicates with different judge plumbing, grading results meant to be comparable |
| C4 | medium | harness — 4 scripts | paths to one home directory | Absolute `/Users/…` in three scripts, `Path.home()/"Documents/…"` in a fourth. Nothing runs on another machine |
| D1 | medium | **library** (`k`, `share`, `hops`) + harness (`CAP`, `K`, `CHUNK`) | undrived constants | `k=32` (mine, arbitrary), `CAP=30`, `K=10`, `share=0.1`, `CHUNK=900`, `hops=1`. Each sets an operating point; none has a reason recorded or a sensitivity check. graphify's equivalent (`max_k=3`, `gap_ratio=0.2`) carries its failure modes and issue numbers in the docstring |
| D2 | medium | harness — extract scripts | per-item failures swallowed | Extract scripts catch, print, continue — three MultiHop-RAG articles were lost until `wc -l` disagreed with 609. A run should end with a count of what did not make it, and fail above a threshold |
| D3 | low | harness — `eval/run_locomo.py` | dead placeholder arms | `run_locomo.py` registers two `lambda …: None` arms for the strong extractor and then bypasses them in the scoring loop — harmless today, a trap for the next reader |
| T1 | high | **tests** — `tests/test_graph.py` | graphs in the suite are toy-sized | The largest graph any test builds is a handful of nodes, so every defect that only appears at scale — A3, and the degeneracy class generally — is invisible to a green suite. 141 tests passed throughout |

**By location: 12 of 15 are in the harness, 2 touch the library, 1 is a gap in the suite.** The harness is what produced every reported number.

## Critical — these invalidate numbers already reported

**A1. The LoCoMo graph has two nodes.** The extraction prompt says "prefer the
speaker's name over a pronoun as the subject", and a conversation has two
speakers, so every edge hangs on one of two subjects. Measured scope of the
graph arm: 97 %, 98 %, 99 %, 86 % of the segment pool across two conversations
and two extractors. An arm that keeps almost everything selects nothing.

*Void:* every `graph`/`hybrid` figure on LoCoMo, both extractors, the
`byheart GRAPH` rows in the graphify comparison, and the claim "graph equals
search to three decimals" — including the $1.25 paid to compare two degenerate
graphs against each other.

**A2. `run_locomo.py:arm_graph` does not call the library.** It re-implements
entity lookup as `subjects |= tokens[stem(word)]` for every query word, with no
ceiling and no ranking. Fixing `Graph.mentions` does not fix this file, and no
test in `tests/` covers it, because it is not library code.

**A3. `Graph.mentions` scaled its threshold with the vocabulary.**
`ceiling = len(nodes) * share` — 30 at 300 nodes, 2 144 at 21 441. Fixed
2026-08-09 by ranking survivors on inverse word frequency and keeping the best
`k`; 141 tests pass and RFC behaviour is unchanged. **No test yet exercises a
graph large enough to have caught it.**

**A4. `mem0_locomo.py` cannot run.** It passes `request_timeout` into mem0's
LLM config; `BaseLlmConfig` rejects the key and the process dies on the first
call. Confirmed against the installed 2.0.17. The intent was real — mem0 offers
no request timeout at all, and an ingest once hung thirteen minutes at 0 % CPU
— but the guard has to sit outside the library, not in its config.

## High — numbers from different files are not comparable

**B1. The retrieval unit differs between scripts that report the same metric.**
`run_locomo.py` ranks *segments* at K=10; `graphify_locomo.py` ranks *turns* at
CAP=30. The same RAG arm scores **0.785** in one and **0.585** in the other.
Both numbers have been quoted. The divergence is documented inside
`graphify_locomo.py` and nowhere a reader of the results would see it.

**B2. Nothing checks whether an arm degenerates.** Coverage, reachability
ceiling and drop rate are computed; **node count and scope fraction are not**,
and those are the two that would have caught A1 in one line. `TESTPLAN.md`
lists "component count" as a free byproduct and no script computes it.

**B3. Hybrid arms cannot show a gain.** `run_locomo.py:arm_hybrid` takes the
lexical top-K first and fills the remainder from the graph — but lexical
already returns K, so the graph contributes nothing by construction. The same
mistake is in the ad-hoc A2 script. A hybrid that never differs from its base
is not evidence of "no gain"; it is arithmetic.

## Medium — duplication that will drift

**C1. Five hand-written `.env` parsers**, in `extract_locomo.py`,
`extract_mhrag.py`, `graphify_locomo.py`, `mem0_locomo.py`, `summarise.py`.
None strips `export ` — a variant of exactly the parsing that once produced a
key two characters too long and cost thirty simulations to an
`AuthenticationError`.

**C2. Library logic re-implemented in eight scripts** — `segments`, `turns_of`,
`rank`, `recall`. Two `rank()` bodies differ only in an empty-pool guard; four
`recall()` bodies agree today and nothing keeps them agreeing.

**C3. `run_jscore.py` and `run_jscore_full.py`** are near-duplicates with
different judge plumbing — two graders where results are meant to be
comparable.

**C4. Absolute paths to one developer's home** in `graphify_locomo.py`,
`extract_mhrag.py`, `mem0_locomo.py`, plus `Path.home()/"Documents/..."` in
`extract_locomo.py`. Nothing here runs on another machine.

## Medium — constants nobody derived

**D1.** `k=32` in the new `mentions` (mine, arbitrary), `CAP=30`
(`graphify_locomo`), `K=10` (`run_locomo`, `run_anchor`), `share=0.1`,
`CHUNK=900`, `depth/hops=1`. Each silently sets an operating point; none has a
recorded reason or a sensitivity check. For comparison, graphify's own seed
selection uses `max_k=3, gap_ratio=0.2` with the failure modes written into the
docstring and issue numbers attached.

**D2. Per-item failures are swallowed.** The extract scripts catch, print and
continue, so three MultiHop-RAG articles were lost until a `wc -l` disagreed
with 609. Printing is not reporting: the run should end with a count of what
did not make it, and a non-zero exit if it exceeds a threshold.

## What to do, in order

1. Write the degeneracy check as code — node count, subject count, scope
   fraction — printed before any graph result, marking an arm degenerate above
   50 % scope. Nothing else is worth measuring until this exists (B2).
2. Point `run_locomo.py` at the library instead of its own copy (A2).
3. Rewrite the dialogue extraction prompt so subjects are not only speakers
   (A1), then re-run the LoCoMo graph arms.
4. Add a large-vocabulary graph to `tests/` so A3's class cannot return.
5. Move the mem0 timeout outside the library config (A4).
6. One `.env` reader, one `rank`, one `recall`, imported (C1, C2).
7. State every constant's operating point in `TESTPLAN.md`, with a sensitivity
   run for `k` and `CAP` (D1).

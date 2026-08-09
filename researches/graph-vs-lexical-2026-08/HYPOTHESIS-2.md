# Hypothesis 2 — a stronger extractor could close the gap

Recorded 2026-08-09, **before any run**.

## A correction to the record first

`HYPOTHESIS.md` calls this idea "already measured against" and cites
`kimi-k2.6` producing a worse graph than `gpt-oss-120b`. That was overstated.
Half of the evidence is void:

- the downstream comparison (0.585 against 0.572) was computed on the LoCoMo
  arm, whose graph had **two nodes** — withdrawn along with everything else on
  that stand;
- what survives is structural: kimi's edges reached less of the annotated
  evidence, 78.3 % / 67.6 % against 83.9 % / 76.4 %. But that was on dialogue,
  with the prompt that made the speaker the subject and produced a two-node
  graph, so it says more about the prompt than about the model.

The counter-evidence is therefore weak and the hypothesis is live.

## The claim

Extraction quality, not the idea of a graph, is what loses on prose. A model
that reads the corpus better — resolving "Sam" and "Sam Bankman-Fried" to one
node, naming entities consistently across articles, choosing the relation that
carries the fact — would produce a graph that connects where ours merely
touches, and the walk would then reach what BM25 does not.

## What in our graph the claim points at

Measured, on the free-vocabulary extraction:

| | |
|---|---:|
| nodes appearing in **more than one article** | **30 %** |
| nodes appearing in exactly one | 70 % — dead weight in a traversal |
| invented locators, caught and dropped | ~1.5 % |
| distinct relation types | 12 417 over 25 523 edges |

Seventy per cent of the graph cannot bridge anything. If that is naming — the
same entity written four ways across four articles — a better reader fixes it
and the bridge count rises. **That is the mechanism, and it is checkable
without running retrieval at all.**

## What argues against

**The ceiling is not where the hypothesis needs it.** BM25 already finds at
least one gold article on **99.1 %** of questions and scores 0.749. A graph
cannot occupy headroom that is not there; it can only displace good candidates
with worse. Hypothesis 1 died on exactly this, and no extractor changes it.

**A2.5 showed the failure is coverage, not precision.** Cleaner edges made the
graph worse because there were fewer of them. A stronger model that is also
*more* selective would repeat that result at a higher price.

**Reasoning models have a failure mode that looks like weakness.** Measured:
`kimi-k2.6` returned empty content on 38 of 54 sessions at a 4 000-token
budget, having spent it all before writing a character. Any run here must
calibrate the budget per model until truncation is gone, and report the
budget as a cost line rather than equalising it.

## The test, staged so the cheap half can kill it

**Stage 1 — structure only, ~$3, no retrieval.** Extract the same **100
articles** with a stronger model and with `gpt-oss-120b`, and compare:

- share of nodes appearing in more than one article (**the bridge rate**);
- distinct relation types per hundred edges;
- share of gold evidence articles reachable through the graph at all;
- dropped-locator rate;
- tokens and dollars.

**Gate:** if the bridge rate does not rise by at least half — 30 % to 45 % —
the hypothesis is refuted for the price of a coffee, because a graph that
connects no better cannot retrieve better.

**Stage 2 — only if stage 1 passes.** Full extraction and the A2 table, three
arms and controls, one variable.

## The model

Ours is `openai/gpt-oss-120b` at $0.04 / $0.17 per million. Candidates, priced
against it:

| model | in | out | × ours |
|---|---:|---:|---:|
| `deepseek/deepseek-v3.2` | 0.27 | 0.40 | 2× |
| `google/gemini-3.5-flash-lite` | 0.30 | 2.50 | 15× |
| `moonshotai/kimi-k2` | 0.57 | 2.30 | 14× |
| `x-ai/grok-4.3` | 1.25 | 2.50 | 15× |
| `openai/gpt-5.6-terra` | 1.00 | 6.00 | 35× |

**Chosen by the user: `openai/gpt-5.6-luna`** — $0.10 / $0.60, four times our
output price. A frontier-family model at a mid price, which is the useful
place to probe: if reading quality is the lever, four times should already
move the bridge rate, and if it does not, fifteen times is unlikely to.
Full-corpus cost if stage 2 runs: roughly **$1.60**, against $0.44 for ours.

## Predictions, recorded now

- Relation vocabulary stays large under a free-vocabulary prompt regardless of
  model — the sprawl is a property of prose, not of the reader.
- The bridge rate rises, but by **single-digit points, not by half**: entity
  naming is genuinely inconsistent across independent news outlets, and no
  reader can merge what the sources do not share.
- Stage 1 therefore fails its gate, and stage 2 is not run.
- If stage 2 were run anyway, the graph would improve by a few points and still
  lose to BM25, because 99.1 % coverage leaves nothing to win.

**What would change my mind:** a bridge rate above 45 %. That would mean our
extraction, not the corpus, was fragmenting the entity space — and then the
whole prose result deserves a re-run rather than a footnote.

---

# Outcome — the claim holds, the gate was wrong, 2026-08-09

Run the same day. Extraction: 606 of 609 articles by `openai/gpt-5.6-luna`,
1.65 M tokens in, 1.62 M out, **$1.14** against $0.44 for `gpt-oss-120b`.

## The gate said stop. It was measuring the wrong thing.

| | gpt-oss free | gpt-oss typed | **gpt-5.6-luna** |
|---|---:|---:|---:|
| edges | 25 523 | 8 175 | **31 054** |
| nodes | 21 569 | 8 146 | **31 658** |
| **bridge rate** | 29.7 % | 29.6 % | **22.3 %** |
| relation types | 12 417 | 25 | 10 649 |
| cost | $0.44 | $0.26 | $1.14 |

By the gate — bridge rate must rise from 30 % to 45 % — the stronger model
**failed twice over**: it fell to 22.3 %. The run continued anyway, at the
user's insistence, on the grounds that the gate rested on a proxy nobody had
validated. That was the right call.

## The retrieval went the other way

816 questions, 10 articles per answer, one cap, one scorer. The first three
rows reproduce the earlier run to three decimals, so the fourth is a model
difference and not run-to-run noise.

| arm | recall | fully | at least one | paired vs BM25 | p |
|---|---:|---:|---:|---:|---:|
| our BM25 | **0.749** | **0.400** | 0.991 | 0–0 | — |
| graph · gpt-oss free | 0.648 | 0.268 | 0.971 | 8–115 | ~0 |
| graph · gpt-oss typed | 0.622 | 0.262 | 0.949 | 11–123 | ~0 |
| **graph · gpt-5.6-luna** | **0.685** | **0.344** | 0.961 | **45–90** | 0.0001 |
| control: oracle | 1.000 | 1.000 | 1.000 | — | — |
| control: noise | 0.015 | 0.000 | 0.044 | — | — |

**A stronger reader builds a graph that retrieves better.** Recall +3.7 points,
fully answered +7.6 — more than half the gap on the metric that counts whole
answers. In paired terms the change is larger than the averages suggest:
questions won against BM25 rise from **8 to 45**, questions lost fall from 115
to 90.

**It still loses to BM25**, 0.685 against 0.749.

## The gate was the mistake, and the lesson is the same one as the rest of the day

Bridge rate was chosen as a stand-in for "does the graph connect", and it
predicted the **opposite sign**. A hypothesis would have been closed on a proxy
that had never been checked against the thing it stood for.

Why it misleads: luna extracts 47 % more entities, so the *share* that recur
falls even though the *number* of bridges rises. Finer reading looked like
fragmentation when measured as a ratio; measured as retrieval it is coverage —
more things named, more chance the needed one is on the walk.

Four unvalidated proxies were used today. This is the first whose failure was
caught before it cost a conclusion, and only because the run went ahead against
the gate.

## Standing

- **Extraction quality is a live axis.** Unlike a typed vocabulary, which made
  things worse, a better reader moves the result materially and in the
  expected direction.
- **It does not overturn the headline.** On prose, with extracted edges, BM25
  still wins; 2.6× the extraction cost buys a third of the gap.
- **More entities beat fewer.** Both this result and A2.5 point the same way:
  the graph's binding constraint on prose is coverage, not tidiness.

---

# Second run — a stronger model again, and the trend breaks

`openai/gpt-5.6-terra`, all 609 articles, **$9.00** — eight times luna, eleven
times `gpt-oss-120b`. Every arm re-measured in one pass so the table comes from
one code path; BM25 and the free `gpt-oss` graph reproduced the earlier dump on
**all 816 questions with zero disagreements**, so there is no seam between runs.

| extractor | articles | edges | nodes | cost | recall | fully | at least one | paired vs BM25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| — (BM25 only) | — | — | — | **$0** | **0.749** | **0.400** | 0.991 | 0–0 |
| gpt-oss-120b, free | 608 | 25 523 | 21 569 | $0.78 | 0.648 | 0.268 | 0.971 | 8–115 |
| gpt-oss-120b, typed | 608 | 8 175 | 8 146 | $0.52 | 0.622 | 0.262 | 0.949 | 11–123 |
| **gpt-5.6-luna** | 606 | **31 054** | **31 658** | **$1.18** | **0.685** | **0.344** | 0.961 | **45–90** |
| gpt-5.6-terra | 609 | 27 031 | 26 393 | **$9.00** | 0.645 | 0.273 | 0.963 | 24–127 |
| control: oracle | — | — | — | — | 1.000 | 1.000 | 1.000 | — |
| control: noise | — | — | — | — | 0.015 | 0.000 | 0.044 | — |

**Price does not buy graph quality, and the relationship is not monotone.** The
best extractor sits in the middle of the price list: terra at $9.00 scores
0.645, level with `gpt-oss-120b` at $0.78 and below luna at $1.18. Eight times
luna's cost for a worse graph.

**Volume predicts roughly and not reliably.** Ordered by nodes: luna 31.7 k →
terra 26.4 k → gpt-oss 21.6 k → typed 8.1 k. Ordered by recall: luna → gpt-oss
≈ terra → typed. Terra has a fifth more nodes than `gpt-oss` and retrieves no
better, so "more entities is better" holds at the extremes and breaks in the
middle. What makes luna's graph the best at a comparable size is **not
established** — and saying so is the point, since three explanations were
offered today for movements that turned out to be defects.

**One thing terra does best, and it does not help.** Zero invented locators out
of 26 924, against ~1.5 % for `gpt-oss`. Precision in attribution is real and
the metric is indifferent to it.

## A correction to every cost figure in this study

The numbers above are OpenRouter's **billed** cost, taken per call from the
usage object. Earlier figures in these documents were computed from the price
table and are roughly **half the truth** — `gpt-oss` free was reported as $0.44
and actually cost $0.78, the typed run $0.26 against $0.52. The difference is
cache-write tokens, which the usage object shows at nearly the full prompt
length on every call and which bill on top of the input rate.

Cheap extraction is still cheap, and the ranking between models is unchanged.
But an extraction budget planned from a price list will be out by a factor of
two.

## Where hypothesis 2 stands after both runs

**Upheld in the weak form:** a different extractor moves retrieval materially —
luna is +3.7 recall and +7.6 whole answers over `gpt-oss`, questions won
against BM25 rising from 8 to 45.

**Refuted in the strong form:** "stronger is better" does not hold. The most
expensive model tested is not the best, and no extractor closes the gap to
BM25. On prose, with edges a model had to find, lexical search wins — and it
wins for free.

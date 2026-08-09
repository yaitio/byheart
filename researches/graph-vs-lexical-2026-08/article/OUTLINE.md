# Article outline — should you put a graph next to your search?

**Target 3 800 words** · twelve sections · seven figures · three tables.
Budgets below are ceilings, not quotas; the last six hundred words come out of
the mechanism paragraphs if the piece runs long.

Working titles: *"When a knowledge graph beats search, and when it quietly
costs you"* · *"We went looking for a reason to ship a graph. Here is what we
found instead."*

**Promise to the reader.** By the end they can decide, for their own corpus,
whether a graph is worth building — with two measurements they can run before
spending anything, and four levers they can skip because we already pulled
them.

---

## 1 · Why we went looking · 400 words

We build a memory engine and defend its simplicity: every part earns the code
that carries it. A second retrieval path beside BM25 is expensive — an
extraction pass over the whole corpus, a share of the answer budget, traversal
code to maintain forever, and a graph to keep in sync.

So the question was never "are graphs interesting". It was **is there a case
where a graph beats lexical search by enough to pay for itself.** We went
looking for that case expecting to find it, and the piece is what we found
instead.

State the frame honestly up front: this is a negative result with one positive
region inside it, and the useful part is the boundary.

*No figure.*

## 2 · We found the case: relations a corpus declares about itself · 450 words

300 RFCs. The series states its own structure in document headers —
`Obsoletes: RFC 2818`, `Updates: RFC 7231` — so a graph exists for free,
parsed, no model, no extraction error possible. 2 577 edges over 300 nodes at
**$0**.

**The graph beats our own BM25 by seventeen points: 0.897 against 0.726,
20 questions to 1 paired, p ≈ 2·10⁻⁵.** On the multi-hop class specifically,
0.941 against 0.782. Controls in the same table: oracle 1.000, noise 0.033.

Say what the questions are (multi-hop and revision chains, `local` excluded
because they name no document and a graph correctly has no entry point), and
what a "unit" is.

So the feature is justified — on one corpus in the world. That is not a feature.

*Figure 1, left half — the slope.*

## 3 · It did not survive extraction · 500 words

Same code, same protocol, same cap, same scorer. New corpus: 609 news
articles, MultiHop-RAG, 816 questions each needing three distinct articles.
Nobody declared anything, so a model found the edges — `gpt-oss-120b`,
25 523 edges, $0.78.

**The graph loses by ten points: 0.648 against 0.749, 8 questions to 115.**

**And here is the part that generalises.** Plain BM25 already finds at least one
gold article on **99.1 %** of questions. There is no headroom for a second path
to occupy — only room to displace a good candidate with a worse one, which is
what the walk does. The graph is not failing to reach: it reaches on 97 % and
fails to *complete*, 27 % of questions fully answered against BM25's 40 %.

The instruction to carry away is not ours, it is the reader's: **measure your
lexical baseline before building anything.** We compared against a weak
hand-rolled BM25 twice before noticing, and got the wrong sign both times.

*Figure 1, right half. Figure 2 — headroom.*

## 4 · How this is measured, and why the protocol looks like that · 450 words

The section that makes the rest believable. Every rule below exists because we
broke it first — say so, with the number each break cost.

- **One unit, one cap, every arm.** `Corpus.search` reserves a budget of its
  own, so the graph arm returned a median of **17 units against the lexical
  arm's 10**. That alone reversed the first reading of the RFC stand.
- **One scorer.** The lexical arm ranked through the store's index, the graph
  arm through a second one fitted over the walk's own neighbourhood, where the
  topic's words appear everywhere and their idf collapses. Identical
  candidates: **0.426 locally against 0.515 on corpus statistics.**
- **Controls in the same table.** An oracle handed the annotated evidence must
  score ≈1.0 and a noise arm ≈0, or the metric is broken rather than the
  system. Both stands: 1.000 and ≤0.033.
- **The shape of the graph printed before any score.** An arm that returns most
  of the corpus has selected nothing. One stand's graph turned out to have
  **two nodes** — the extraction prompt made the speaker the subject and a
  dialogue has two speakers — and every number from it was void.
- **Paired sign test, and fewer than six discordant questions means no
  evidence** whatever p says.
- **Numbers recomputed from per-question rows**, never from a printed summary.

Close with the honest total: **the same stand was read four times in one day**
— graph wins 17–0, loses 6–15, wins 15–7, wins 20–1 — and only the last holds
every rule at once. The lesson is not about graphs: before comparing two runs,
write both configurations down and list what differs.

*Figure 7 — operating points, the reach curve.*

## 5 · Lever one: constrain the relation vocabulary · 400 words

The first thing anyone tries and the standard advice: give the model a schema.
We gave it 24 relation types and forbade anything else.

**The instrument worked perfectly** — 25 distinct types instead of 12 417, one
violation in 8 175 edges. A model held to a closed vocabulary does hold.

**Retrieval got worse: 0.622 against 0.648.** The mechanism, measured rather
than asserted: edges fell from 25 523 to 8 175, bridge nodes from 6 353 to
2 410, and "at least one gold article found" from 97.1 % to 94.9 %. The walk
stopped reaching. A vocabulary filter narrow enough to be useful narrowed it to
**10 % of questions, adding 0.12 articles each** — lexical search with extra
steps, reported as degenerate rather than as a near-tie.

Precision the walk did not need, bought with coverage it did.

*Figure 3.*

## 6 · Lever two: maybe our traversal is the bad part · 400 words

A fair suspicion, tested directly: **the same edge set, two engines.** We wrote
our graph into graphify's format and asked their walk the same questions.

On identical edges ours scores 0.648 and theirs 0.291; on RFC, 0.897 against
0.185. Whole answers 26.8 % against 2.8 %. Their walk reaches nothing at all on
a third of questions where ours reaches something on 97 %.

**The verdict does not change: both graph engines lose to lexical search on
prose.** That is what the step is for — our implementation is not what holds
the result down.

Then the caveat, plainly and without hedging, because it is real: graphify is
built for **code** graphs, where edges come from a parser, are sparse and
directional, and the output is meant to reach a language model whole rather
than be cut to ten. On a citation-dense prose graph their seeded depth-2 BFS
floods — from one RFC it reached 281 of 300 nodes. This is a fair test of graph
*retrieval* in the general case and not a verdict on their product.

*Table only. A chart here would read as a scoreboard.*

## 7 · Lever three: maybe the graph was built by too cheap a model · 550 words

Four extractions of the same corpus, $0.52 to $9.00, everything else fixed.

| extractor | cost | recall | whole answers | vs BM25 |
|---|---:|---:|---:|---:|
| gpt-oss-120b | $0.78 | 0.648 | 0.268 | 8–115 |
| gpt-oss-120b, typed | $0.52 | 0.622 | 0.262 | 11–123 |
| **gpt-5.6-luna** | **$1.18** | **0.685** | **0.344** | **45–90** |
| gpt-5.6-terra | **$9.00** | 0.645 | 0.273 | 24–127 |

**The extractor matters and it matters a lot.** `luna` took whole answers from
26.8 % to 34.4 % and questions won against BM25 from 8 to 45.

**Price is not the axis.** The best model sits in the middle of the list; eight
times its cost bought a worse graph. Volume does not explain it either —
`terra` carries a fifth more nodes than `gpt-oss` and retrieves no better. And
the most expensive model is the only one that invented **zero** locators out of
26 924, which the metric is entirely indifferent to.

The honest reading: **pick the extractor for the task and measure it.** Three
models on one corpus cannot rank models in general, and we do not know why
`luna`'s graph is best at a comparable size. Say so rather than invent a
mechanism — we invented three today and all three turned out to be our own
defects.

**Footnote on cost.** These are billed amounts read per call, not price-list
arithmetic. The price list understates by roughly **half**: cache-write tokens
bill on top of input at nearly the full prompt length. An extraction budget
planned from published rates will be out by a factor of two.

*Figure 4 — cost against recall, log scale, BM25 as a line at $0.*

## 8 · Lever four: maybe the entities are named inconsistently · 300 words

The last repair worth trying, and the one an index genuinely cannot do. If one
article says "SBF" and another "Sam Bankman-Fried", no lexical index will join
them; a graph with canonical nodes would.

We counted. Of 483 questions where BM25 finds part of the gold and loses the
rest, the entity connecting the found article to the lost one is spelled
**identically in 476 — 98.6 %. Spelled differently: zero.** Crude
normalisation moves the share of gold pairs sharing an entity from 93.4 % to
93.5 %.

There is nothing to canonicalise. The one niche a graph must own is empty here
— and flag the boundary: on medical, legal or multilingual text, thick with
abbreviations, this could read differently.

*Figure 5.*

## 9 · What actually separates the two corpora · 400 words

Not the vocabulary. Not the naming. **How many ends a relation has.**

`Obsoletes:` from one RFC leads to exactly one document and it is the one the
question is about: the walk reaches **2 nodes of 300**. "Mentions Amazon" leads
to fifty articles: the walk reaches **77 of 606**. The first narrows by 150 and
lands on the answer; the second narrows by 8 and leaves a ranking problem —
which is the problem an inverted index was built for.

A model can be asked to declare relations and it will, obediently, ten thousand
types when free and twenty-five when constrained. What it cannot do is make a
relation **selective** when the world's relation is not. There genuinely is a
link between an article about an Amazon sale and one about Alexa. It narrows
nothing.

That is why prose cannot be brought to RFC's form, and the reason is not that
the model fails to declare. **There is nothing to declare**: a relation leading
from one document to precisely the one needed does not exist in a news corpus.
It exists in a specification series because an author sat down and wrote it,
knowing which document they were replacing.

*Figure 6 — fan-out.*

## 10 · Run this on your corpus before you build anything · 300 words

Two measurements, both cheap, both before any extraction spend.

**One — your lexical ceiling.** Take a hundred questions with known evidence.
What share does BM25 already answer at least partly? Ours was 99.1 % and that
was the whole story. Above roughly 95 %, a graph has nowhere to go.

**Two — your fan-out.** Take a typical relation and count how many documents
one edge leads to. Single digits out of hundreds: build the graph. Tens out of
hundreds: do not.

The recipe is ten lines and runs against any corpus with annotated evidence —
`article/RECIPE.md`, with a script that prints both numbers. State plainly that
this is a recipe over the library's primitives and not a shipped one-call
feature.

*No figure — code block.*

## 11 · What we shipped · 200 words

The graph stays in the library and is **not a default**. The documentation says
when to reach for it: corpora whose authors already recorded what points at
what — specifications, codebases, catalogues, revision histories, standards
with `supersedes`, package trees with `depends-on`.

Three defects found along the way are fixed with tests that fail on the old
code: the entry-point threshold that stopped discriminating as the vocabulary
grew, the rescoring that recomputed idf inside the walk's own neighbourhood,
and the harness that re-implemented the library instead of calling it.

## 12 · What we do not know · 250 words

- **Recall of evidence, not answer quality.** A graph might surface a bridging
  fact that makes an answer derivable without improving recall. A judge would
  see that; this does not.
- **Two corpora, both documents.** Dialogue is unmeasured — the numbers we had
  were void and are withdrawn, not replaced.
- **Why `luna` is best at a comparable graph size** is unexplained.
- **Entity naming was clean here.** Corpora thick with abbreviation may differ.
- **One traversal implementation each.** graphify was run outside its domain,
  and a differently tuned walk might change the engine comparison.

Close on the frame from section 1: we went looking for a reason to ship a
graph. We found a narrow one, and the useful output is the boundary and the two
measurements that locate it.

---

## Accompanying materials

| file | what it is |
|---|---|
| `figures/*.svg` | seven figures, generated from per-question rows by `../stands/figures.py` |
| `RECIPE.md` | the two measurements a reader runs, with a runnable script |
| `NUMBERS.md` | every claim in the piece mapped to the file and table it comes from |
| `../raw/*_rows.jsonl` | per-question rows behind every table |

## Deliberately out

**The full methodology piece.** Section 4 carries three hundred words of it as
the origin of the protocol; the rest — four unvalidated proxies, one caught
only because a gate was overruled — is a different article about measurement
discipline, and mixing them weakens both.

**Engine-versus-extractor as a headline** (36 points of spread against 6). True
and load-bearing inside section 6, but it rests on running a competitor outside
its domain and does not belong on the cover.

# Before you build a graph: two measurements

Both run before any extraction spend. Neither needs a model. The second can be
estimated from a few hundred hand-made edges rather than a full pass.

```bash
python stands/decide.py \
  --corpus passages.jsonl \
  --questions questions.jsonl \
  --edges sample_edges.jsonl \
  -k 10
```

One JSON object per line:

```
passages.jsonl    {"text": "...", "source": "doc17#p3"}
questions.jsonl   {"question": "...", "evidence": ["doc17#p3", "doc4#p1"]}
sample_edges.jsonl {"s": "...", "p": "...", "o": "...", "src": "doc17#p3"}
```

`-k` is your real answer budget in documents, not a benchmark default.

## What it prints, on the corpus from this study

```
  BM25 finds at least one gold document    99.1%
  BM25 finds every gold document           40.0%
  → nothing left for a graph to occupy

  documents a walk reaches, median             83
  as a share of the corpus                  13.7%
  narrowing factor                              7×
  → do not build it — the walk gathers rather than narrows
```

Both numbers reproduce the study's own measurements — 99.1 % and 40.0 % from
the per-question rows, 83 of 607 against the 77 of 606 measured through the
retrieval path — and the verdict matches the outcome: the graph lost 8–115.

## Reading the two numbers

**Your lexical ceiling.** A graph can only occupy what lexical ranking has
left. Above roughly 95 % of questions already reached at least partly, there is
nowhere to go — a second path can only displace a good candidate with a worse
one, which is what ours did.

**Your fan-out.** How much of the corpus a walk reaches from a real question.
Under 3 %: an edge lands you on the answer, build the graph. Over 8 %: the walk
gathers instead of narrowing and hands you a ranking problem, which is what an
inverted index is for.

## Two honest limits on the thresholds

**The middle of the scale is unmeasured.** The 3 % and 8 % come from two
corpora and nothing between them: RFC reaches 0.7 % of its corpus and the graph
wins by seventeen points; news reaches 13.7 % and the graph loses by ten. There
is no point in this study between 3 % and 8 %, so the script says "borderline —
measure retrieval before committing" there rather than pretending to know.

**Measure the walk, not the vocabulary.** The first version of this script took
the median document count over all entities and reported 0.2 %, recommending a
graph on the corpus where a graph loses. Seventy per cent of extracted entities
appear in exactly one document, so any average over entities describes leaves,
not the hubs a walk actually travels through. The quantity is what the walk
reaches from the entities a *question* matches.

## What this is not

A shipped feature. It is a recipe over `Graph.mentions`, `neighbours` and
`sources_for` — about a hundred lines you can read end to end, disagree with,
and adapt to how your own document identifiers are shaped. `doc_of()` splits on
`#`; change it if yours differ.

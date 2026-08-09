# Knowledge, Graph, Corpus — sources beside the conversation

The conversation memory holds the dialogue. This layer holds everything else:
documents you want the model to reach for, and — optionally — a graph over
them. It plugs into `Memory(external=…)`, so a memory with sources composes
exactly like one without.

Four objects, and they are independent. Use `Knowledge` alone if all you want
is a corpus. Add `Graph` only if the measurement in [when a graph pays for
itself](#when-a-graph-pays-for-itself) says it will.

```python
from yait_byheart import Knowledge, Graph, Corpus, Memory

books = Knowledge("books.db")
books.add([{"text": "Oslo is the capital of Norway.", "source": "atlas#p1"}])

mem = Memory(budget=4000, external=books)
mem.append("user", "where should I fly into?")
mem.compose("what is the capital of Norway?")
```

---

## `Knowledge` — a corpus you can search

A document store with lexical retrieval and no infrastructure. Backed by
SQLite FTS5 on disk, or held in memory when you pass `"memory"`.

```python
k = Knowledge("corpus.db")          # a file
k = Knowledge("memory")             # in process, nothing written
k.add(docs)                         # {"text": ..., "source": ...}
k.search("query", k=10)             # documents, no scores
k.delete(ids); len(k); list(k)      # iteration is the migration primitive
```

**Scores are not returned, deliberately.** A number from one corpus and a
number from another are not on the same scale, and the memory rescores every
candidate against the conversation in a single index. A store's job is recall.

**`add` accepts another `Knowledge`.** That is how a corpus moves between
backings without an export format: `Knowledge("new.db").add(old_store)`.

**Choose the backing by cold start, not by volume.** In-memory rebuilds its
index on every process start; a file does not. A lambda that runs for two
seconds cares about the difference, a long-lived service does not.

---

## `Graph` — edges and aliases on disk, indexes in memory

Two append-only logs are the truth: edges, and aliases. Everything a query
touches — adjacency, the token index, canonical identity — is rebuilt from them
in one pass and thrown away freely.

```python
g = Graph("books.edges.jsonl")
g.add([{"s": "Oslo", "p": "capital_of", "o": "Norway",
        "src": "atlas#p1", "q": "Oslo is the capital of Norway"}])

g.mentions("what about norway")     # entities named in a query
g.neighbours("Oslo", hops=1)        # what it connects to
g.sources_for("Oslo")               # locators, to join back to a corpus
g.path_between("Oslo", "Stockholm") # the multi-hop case
g.communities(relations=("obsoletes",))
```

**The package makes no model call.** Pulling entities and relations out of prose
takes one; feeding them in does not. That is what turns a corpus into a *file*
you can copy rather than a service someone has to keep running, and it is worth
more than shipping an extractor.

**Entities are not resolved in the log.** Two hundred pages later "the capital"
turns out to be "Oslo"; if canonical ids were baked into the edges that
discovery would be a rewrite. `alias()` appends, identity is a union-find at
index time, and a wrong merge is corrected by appending a denial —
`alias(..., retract=True)` — never by editing history.

**Every edge carries where it came from.** `src` is what joins back to a
`Knowledge` store, so an answer can be a passage rather than a paraphrase. `q`,
the sentence the edge came from, is what makes an edge someone else built
checkable at all.

**`forget(src)` retires every edge from one source and erases its quotes**,
leaving a tombstone so `seq` is never reused.

### Two constants worth knowing about

`mentions(query, share=0.1, k=32)` decides where a walk starts. Words carried
by more than `share` of the vocabulary are dropped as naming nothing; the
survivors are ranked by the rarity of the word that matched them and the best
`k` are kept.

`k = 32` was chosen on what the walk *reaches*, never on a score. On a
21 569-node graph the median share of the corpus reachable at one hop runs
1 % · 6 % · **13 %** · 26 % · 61 % · 83 % for k = 4 · 16 · **32** · 64 · 128 ·
512. Past sixty-odd the walk stops narrowing anything. On a small graph the
value never binds.

`hops=1` for the same reason: one hop reaches 14 % of a corpus, two reach 70 %.

---

## `Corpus` — the store and its graph, read together

```python
c = Corpus(store, graph, k=10, hops=1, relations=("obsoletes", "updates"))
c.search("what replaced RFC 4507?")
mem = Memory(budget=4000, external=c)
```

Lexical hits come first, then what the walk added — and **the walk is given a
budget of its own** rather than the leftovers: `search` returns up to `k * 2`.
A hybrid capped at `k` cannot show the graph contributing anything, because
lexical ranking already fills every slot.

**A reached entity is a scope, not a list of passages.** The obvious version —
collect the `src` of every edge reached — was tried and is wrong: a citation
edge's locator points at where the citation was *written*, which is a
references section. Asked what replaced RFC 1766, it returned "§7 References".

**`relations=` matters more than it looks.** A walk that cannot tell an
assertion from a mention drags in citations. On the RFC corpus, filtering to
`obsoletes`/`updates` scores 0.429 against 0.404 unfiltered, and unfiltered
loses significantly on the harder split.

---

## `pack` — a corpus and its graph as four files

```python
from yait_byheart import pack
pack.write("physics.pack", graph, corpus=store, about="Physics, 300 books")
pack.verify("physics.pack")          # digest over the manifest
pack.read("physics.pack", into="local.db")
```

Four files, and one of them can be left out: omitting `quotes.jsonl` produces
an index-only pack, which is how a pack stays on the right side of copyright
without becoming a different format. The digest is a chain over the manifest,
so a removed record is caught rather than silently missing.

---

## When a graph pays for itself

The honest part, and the reason this section exists at all. A graph is a second
retrieval path: it costs an extraction pass, a share of the answer budget, and
code to maintain. It does not always earn that.

**Measured, on two corpora of documents** ([the study](../researches/graph-vs-lexical-2026-08/)):

| corpus | where edges come from | lexical | graph |
|---|---|---:|---:|
| 300 RFCs | declared in `Obsoletes:` headers | 0.726 | **0.897**, 20–1 |
| 609 news articles | extracted by a model | **0.749** | 0.648, 8–115 |

Same code, same protocol. **A graph wins where the corpus declares relations
that lead somewhere in particular, and loses where a model had to find
relations that lead everywhere.**

`Obsoletes:` from one RFC leads to exactly one document — a walk reaches 2 nodes
of 300. "Mentions Amazon" leads to fifty articles — a walk reaches 77 of 606.
The first narrows and lands on the answer; the second hands you a ranking
problem, which is what an inverted index is for.

**Three repairs that do not work**, each measured rather than reasoned about:

- **a closed relation vocabulary** — 25 types instead of 12 417, held perfectly,
  and retrieval got *worse* (0.622 against 0.648) because the edge count fell by
  two thirds and the walk stopped reaching;
- **a stronger extractor** — helps, but not monotonically in price: the best of
  four models sat in the middle of the price list and eight times its cost
  bought a worse graph;
- **canonicalising entity names** — nothing to fix on that corpus: of 483
  questions where lexical search finds part of the evidence, the connecting
  entity was spelled identically in 476 and differently in **zero**.

### Two measurements to run first

Before paying for an extraction pass, run
[`decide.py`](../researches/graph-vs-lexical-2026-08/stands/decide.py) on your
own corpus.

**Your lexical ceiling** — the share of questions plain search already answers
at least partly. Above roughly 95 % there is nothing left for a graph to
occupy.

**Your fan-out** — how much of the corpus a walk reaches from a real question.
Under 3 %: build the graph. Over 8 %: do not. Between them this study has no
data, and says so.

**Where a graph is worth it:** specifications, codebases, catalogues, revision
histories, package trees — corpora whose authors already recorded what points
at what, with a `supersedes`, a `depends-on`, a `part-of`.

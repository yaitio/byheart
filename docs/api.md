# API

Everything the package exposes. Two verbs carry the work — `append` what
happened, `compose` what to send — and the rest is configuration and
housekeeping.

```python
from yait_byheart import Memory

mem = Memory(budget=20_000)
mem.append("user", "we decided on 55 euro a month", when="8 May, 2023")
result = mem.compose("what did we decide about pricing?")
```

---

## `Memory(...)`

All parameters are keyword-only. Every default below is either measured or
marked as a guess.

| parameter | default | what it does |
|---|---|---|
| `budget` | `20_000` | **Characters**, not tokens — roughly 5 000 tokens of English. Below this the whole history is sent as-is; above it, a view is assembled. |
| `chunk` | `900` | Characters of conversation per boundary when nobody supplies boundaries. Capped at half the budget, so units always fit. |
| `retriever` | `BM25()` | Anything with `fit(docs)` and `rank(query)`. |
| `boundaries` | `None` | A callable that finds topic boundaries better than a counter. See below. |
| `stability` | `0.7` | How much the selection may drift before it is rebuilt. `0` rebuilds every turn. |
| `external` | `None` | A callable returning outside material. See [external-sources.md](external-sources.md). |
| `external_margin` | `0.0` | Widens or narrows the comparison that admits outside material. |
| `external_share` | `0.3` | Floor on the budget share the external block may take. |
| `external_max` | `1.0` | Ceiling on that share, reached when outside material wins decisively. |
| `resolve_time` | `True` | Annotate relative dates at ingest. |
| `ceiling` | `4.0` | How many budgets the array may grow to before a rebuild is forced. **A guess** — see [prompt-cache.md](prompt-cache.md#the-ceiling-is-not-measured). |

### `budget` is in characters

Both people who ran the benches in this repository misread it as tokens at
least once. The parameter keeps its unit because characters are what the code
can count without a tokenizer; plan capacity at roughly ×4.

---

## `append(role, text, *, kind=SAID, source="", when="") -> int`

Records a turn and returns its index.

- **`role`** must be `"user"` or `"assistant"`. Anything else raises
  `ValueError` immediately — a `"system"` turn mid-conversation has no lossless
  repair, and an array carrying one is refused by the provider with no
  explanation of where it came from. System text belongs in your own system
  prompt, outside the memory.
- **`when`** is when the turn was said, in any of `8 May, 2023`,
  `May 8, 2023`, `2023-05-08`, or a longer string containing one of those. It
  is what makes *"last Saturday"* resolvable. Unparseable dates resolve
  nothing rather than guessing.
- **`kind`** and **`source`** are provenance labels (`SAID`, `SUPPLIED`,
  `DERIVED`), carried through and not currently used by retrieval.

```python
i = mem.append("user", "I ran the race last Saturday", when="1:51 pm on 25 May, 2023")
mem.turns[i]["text"]    # 'I ran the race last Saturday'         — as spoken
mem.turns[i]["shown"]   # 'I ran the race last Saturday [20 May 2023]'
```

The stored text is never rewritten. The resolved date is added beside it, and
`shown` is what reaches a model. See [concepts.md](concepts.md#relative-dates).

---

## `compose(query, *, external_query="") -> dict`

Assembles what to send. `external_query` lets outside sources be searched with
different words than the model is asked — useful when the user's phrasing is
conversational and your corpus is not.

The result has the **same keys in both modes**:

| key | meaning |
|---|---|
| `messages` | The array to send. Always in a shape a provider accepts. |
| `mode` | `"passthrough"` below the budget, `"assembled"` above it. |
| `chars` | Size of everything being sent. |
| `selected` | Units chosen. In passthrough, all of them. |
| `of_units` | Units available to choose from. |
| `reselected` | Whether the selection was rebuilt this turn — a cache reset. |
| `stable_upto` | Index of the last message that repeats verbatim between turns. The cache breakpoint. `-1` means nothing is stable yet: mark nothing. |
| `included` | Which raw turn indices reached the model. |

`included` exists so a retrieval failure can be diagnosed instead of guessed
at: compare it against where you know the answer lives.

```python
r = mem.compose("what did we decide about pricing?")
send(r["messages"], cache_control=r["stable_upto"])   # see prompt-cache.md
```

---

## `redact(index) -> None`

Blanks one turn's text in place. For "forget what I just said" — a password
pasted by mistake, a privacy request.

```python
i = mem.append("user", "the server password is hunter2")
mem.redact(i)
```

The turn stays as a placeholder rather than disappearing: every unit boundary
and every `included` index from earlier results is a position in this list, and
shifting positions would silently repoint all of them. The retriever's cache is
invalidated too — without that it would keep matching queries against the
removed words from its own encoding.

Selection is a verbatim one, so this is the only way text stops being
reachable. There is no automatic forgetting.

---

## `to_dict()` / `Memory.from_dict(data, **kwargs)`

Plain JSON-safe data in, a working memory out. Where it lives is your business
— the package has no opinion and no storage.

```python
json.dump(mem.to_dict(), open("mem.json", "w"))
mem = Memory.from_dict(json.load(open("mem.json")), budget=20_000)
```

Configuration is not persisted: pass the same constructor arguments on restore.
What *is* persisted includes the sticky selection, so a restarted process
continues on the same prefix and the provider's cache survives the restart —
which is the point of persisting it at all.

---

## Injection points

### `retriever`

Any object with `fit(docs: list[str])` and `rank(query: str) -> list[int]`
returning document indices best-first.

```python
class MyRetriever:
    def fit(self, docs): ...; return self
    def rank(self, query): return [...]

mem = Memory(retriever=MyRetriever())
```

None ships beyond BM25. A cosine/BM25 hybrid was built and measured: cosine
alone scored 0.745 evidence recall against BM25's 0.832, and fusing them helped
only where a question shared little vocabulary with its answer (+0.037, 3.2 σ)
while hurting where it shared a lot (−0.026, −2.6 σ), netting zero. The one
case that would need it is untested: a corpus in more than one language, where
lexical matching does not degrade but fails outright.

### `boundaries`

A callable receiving the **open stretch only** — the turns since the last
boundary — and returning indices relative to that stretch. It runs only once
the stretch is `chunk` characters long.

```python
mem = Memory(boundaries=lambda tail: [i for i, t in enumerate(tail)
                                      if t["text"].startswith("---")])
```

It sees only the open stretch on purpose: an earlier version handed it the
whole history on every append, which is quadratic work and, for a
model-backed segmenter, quadratic money. Settled boundaries are never
revisited, because they do not move.

An LLM segmenter was written, used to produce the boundaries every benchmark
here ran on, and then measured against plain character counting: 87.8 % against
87.3 % over 385 paired questions, 0.3 σ. It cost about twenty model calls per
conversation and was the only thing in this library that needed a model. It
was removed.

### `external`

A callable receiving a query and returning candidates:

```python
mem = Memory(external=lambda q: [{"text": "...", "source": "docs"}])
```

Candidates carry no scores — scoring is the memory's job, because the decision
to include is a comparison against what the conversation itself found, and a
comparison is only valid when one index produced both sides. Full contract in
[external-sources.md](external-sources.md).

---

## `stats`

A running count, useful for checking that the rules behave as advertised.

| key | |
|---|---|
| `composes` | calls to `compose` |
| `passthrough` | how many were below the budget |
| `reselects` | selection rebuilds — should track subject changes, not turns |
| `over_ceiling` | rebuilds forced by the size ceiling |
| `segment_calls` | model calls made by a `boundaries` callable, if any |

```python
assert mem.stats["segment_calls"] == 0     # nothing here calls a model
```

---

## Not thread-safe

One conversation, one `Memory`, one thread. Two threads appending interleave
the boundary bookkeeping. This is the natural shape anyway.

---

# Sources beside the conversation

Full guide with the measurements behind it: [knowledge.md](knowledge.md).

## `Knowledge(where="memory", *, k=10)`

A document store with lexical retrieval. `where` is a path, or `"memory"` to
keep it in process. Documents are `{"text": ..., "source": ...}`.

| | |
|---|---|
| `add(docs, *, batch=500)` | accepts an iterable **or another `Knowledge`** — that is how a corpus moves between backings |
| `search(query, k=None)` | documents, no scores; a store's job is recall |
| `delete(doc_ids)` · `close()` | |
| `len(k)` · `iter(k)` · `k(query)` | iteration is the migration primitive |
| `doc_id(text, source="")` | the identifier, if you need to compute one yourself |

## `Graph(path)`

Edges and aliases in two append-only logs; every index rebuilt from them.
The alias log sits beside the edge log with `.aliases` before the suffix.

| | |
|---|---|
| `add(edges)` | `{"s", "p", "o", "src", "q", "c", "qual", "rank"}` — only the first three required |
| `alias(alias, of, *, src="", c=1.0, retract=False)` | appends; identity is a union-find at read time |
| `forget(src)` | retires every edge from a source and erases its quotes, leaving a tombstone |
| `mentions(query, share=0.1, k=32)` | where a walk starts — ranked by word rarity, best `k` kept |
| `neighbours(entity, hops=1)` | one hop reaches 14 % of a corpus, two reach 70 % |
| `edges_of(entity, direction="both")` · `sources_for(entity, hops=0)` | |
| `canonical(name)` · `path_between(a, b, max_hops=3)` | |
| `communities(relations=None)` | connected components under chosen relations |
| `manifest()` | counts and digests, for a pack |

## `Corpus(knowledge, graph=None, *, k=10, hops=1, relations=None, communities=False)`

The store and its graph read together. `search` returns lexical hits first,
then what the walk added, up to `k * 2` — **the walk gets a budget of its own**,
because a hybrid capped at `k` cannot show a graph contributing anything.

`relations=` restricts the walk to asserted relations. It matters: a walk that
cannot tell an assertion from a mention drags in citations.

## `pack`

| | |
|---|---|
| `pack.write(path, graph, *, corpus=None, about="")` | four files; omit quotes for an index-only pack |
| `pack.read(path, into=None)` · `pack.verify(path, expect="")` · `pack.digest_of(path)` | the digest chains over the manifest, so a removed record is caught |

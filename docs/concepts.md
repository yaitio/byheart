# How it works

byheart holds a conversation and, on request, decides what part of it to send.
It never rewrites, summarises or extracts. Everything below is one of four
rules and the measurement that put it there.

---

## Turns, units, budget

**A turn** is one message: a role, its text, and when it was said. The list of
turns is append-only. Nothing is ever edited in place except by an explicit
`redact()`.

**A unit** is a run of consecutive turns — the thing retrieval actually picks.
This is where most of the retrieval quality lives, and the reason is dull:

| retrieval unit | evidence recall |
|---|---|
| one turn | 0.723 |
| arbitrary run of turns | 0.823 |
| a topic-aligned run | 0.844 |

Almost all of the distance — 0.100 of 0.121 — comes from *grouping at all*, not
from grouping cleverly. An answer without its question answers nothing; a
question without its answer is unanswered. Glue them together any way you like
and recall jumps. Getting the boundaries genuinely right adds 0.021 more, and
costs about twenty model calls per conversation, which is why byheart cuts by
character count and ships no segmenter. (See
[benchmarks.md](benchmarks.md#segmentation) for that comparison run properly:
87.8 % against 87.3 % on answers, 0.3 σ.)

Boundaries only ever open on a user turn — a reply hanging without its request
is exactly the turn-level split that scores worst.

**The budget** is a character count. It decides between the two modes.

---

## Rule 1 — below the budget, send everything

```
A1 A2 A3 B1 B2 B3 C1 C2  [question]
└──────── all of it ────┘
```

No selection, no work, no risk of dropping the one turn that mattered. A full
history on a warm cache costs a tenth to re-read, and any assembly has to beat
that before it is worth doing.

The budget is set by where long-context quality starts to slip, not by the
size of the context window — the window is far away, quality is not.

---

## Rule 2 — above it, select by relevance

```
question about B:

[B1 B2 B3]  [B7 B8]      A4 A5 B9      [question]
└─ selected, oldest first ┘ └ open ┘
```

Every unit competes, the newest included. Nothing is reserved.

**Recency has no slot of its own.** An earlier version kept the last N turns
unconditionally and selected only from what lay before them — which spends
budget on the newest turns whether or not they have anything to do with the
question. It is also a constant nobody had measured.

The objection to removing it was anaphora: *"fix that"*, *"yes, do it"* carry no
content words, BM25 will never find them, and without their neighbours they are
meaningless. But while a subject holds, the recent turns **are** the subject —
they win on relevance without help. And when the subject changes, the old
recent turns stop being needed for anaphora at the same moment they stop being
worth their space. The reserved slot was solving a problem that solves itself.

Measured against the reserved-tail version on 385 paired questions: +0.8 pp,
1.3 σ — not proof of improvement, but not a regression either, and it removes
a parameter.

If nothing fits at all — a budget narrower than one unit — the best-ranked unit
is sent anyway, whole. An oversized context is a cost; an empty one is a wrong
answer.

---

## Rule 3 — keep the selection still

The selection is recomputed every turn but *adopted* only when it genuinely
moved. Otherwise the previous one is kept, even if the array now runs over
budget.

This is the rule that pays for the library, and it has its own page:
[prompt-cache.md](prompt-cache.md). In one line: a stable selection means a
stable prompt prefix, a stable prefix means the provider's cache holds, and
that is worth **−90.8 %** of the per-turn bill — more than every retrieval
improvement here combined.

"Genuinely moved" is an overlap test, not equality. One unit sliding in or out
is drift; several at once is a new subject. A fixed overlap *ratio* cannot work
at small selections — with two units chosen, swapping one gives 0.33 and every
turn looks like a change of subject — so what counts is how many units moved,
not what share of a small set they happened to be.

---

## Rule 4 — outside knowledge arrives last, on merit

Anything that varies per turn belongs after the stable prefix, or it
invalidates everything behind it. And whether it arrives at all is decided by a
comparison, not a threshold: outside material is included when it beats what
the conversation itself turned up.

Details and the contract for writing a source:
[external-sources.md](external-sources.md).

---

## Relative dates

Not a rule, but the single largest quality gain measured here.

A conversation states time relative to the moment of speaking and almost never
absolutely. Handed the turn and the day it was said, a model is expected to do
calendar arithmetic — every time, for every question. It is bad at it:

```
evidence   "I ran a charity race for mental health last Saturday"
gold       the Sunday before 25 May 2023
answered   1 July 2023
```

byheart resolves the common forms — *yesterday, last night, last Saturday,
three weeks ago, last month* — by arithmetic at ingest. Time-anchored questions
went from 82.5 % to 93.8 %; the overall score moved +3.9 pp at 3.0 σ.

Two decisions, both of which could have gone the other way:

**Annotation, not substitution.** The wording stays and the date is added
beside it — `"last Saturday [20 May 2023]"`. Rewriting the phrase would be
extraction by another name, performed silently and irreversibly at ingest, and
losslessness is the property this whole design is built on.

**Arithmetic, not a model.** Every expression is a fixed pattern over a known
date. A model call would cost money per turn, make ingest non-deterministic,
and answer a question that has exactly one right answer. What cannot be
resolved is left alone: silence beats a confident wrong date.

---

## What this design does not do

- **Nothing is extracted or summarised.** That is the point, and it is also why
  byheart scores about five points below Mem0 on LoCoMo: their extraction step
  buys accuracy that verbatim selection does not.
- **Nothing is forgotten automatically.** The store only grows. `redact()` is
  the only removal, and it is explicit.
- **Contradictions are not resolved at write time.** Both statements are kept
  and the model picks — measured at 92 % correct, and 100 % correct whenever
  both statements reached it. Read-time resolution is also reversible, and
  context-dependent in a way a write-time decision cannot be: *"where do I
  live"* and *"where did I live in March"* are different questions over the
  same data.

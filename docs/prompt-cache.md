# The prompt cache

This is the part that pays for the library. Everything else in byheart is
about *what* to send; this is about what it costs, and it is worth more than
every retrieval improvement measured here put together.

Measured live over thirty turns of a real conversation:

| | effective tokens | cache reads |
|---|---|---|
| no cache | 199 751 | 0 |
| cache, selection rebuilt each turn | 240 295 | 0 of 29 |
| cache, selection held still | **22 212** | **29 of 29** |

**−90.8 %** of the per-turn bill, 8 010 → 740 effective tokens. Note the middle
row: turning caching on *without* holding the selection still is worse than not
caching at all.

---

## Why a memory can have one at all

Providers cache the computed prefix of a prompt and bill a reused prefix at a
fraction of the fresh rate — on Anthropic, a tenth to read against 1.25× to
write. The catch is that it is a *prefix*: the cache holds only up to the first
byte that differs from last time.

A memory that recomputes which past material is relevant on every turn changes
the middle of its message array on every turn. Everything behind that change is
invalidated. The array gets shorter and the bill gets larger.

So byheart holds the selection still (rule 3): it changes only when the subject
genuinely moves. What that buys is visible in the causation, not just the
totals — **100 % of cache misses fall on turns where the selection was rebuilt**
(22 of 22 with the rule off; zero misses with it on).

This is also the one advantage a competitor cannot copy by trying harder. A
memory that runs a fresh similarity search per query has no stable prefix by
construction. It is not a tuning difference.

---

## `stable_upto`

`compose()` returns the index of the last message that repeats verbatim from
turn to turn. Mark that message, and everything up to and including it is
served from cache.

```python
r = mem.compose(question)

if r["stable_upto"] >= 0:
    mark_cache_breakpoint(r["messages"], at=r["stable_upto"])
```

`-1` means nothing is stable yet — a fresh conversation, or one where the
subject just changed. Mark nothing.

The array is laid out so this index is meaningful:

```
[ selected units ................ ]   stable — the same bytes every turn
                                  ↑   stable_upto points here
[ the open stretch ............... ]   grows with the conversation
[ external material, if any ...... ]   varies with the query
[ the question ................... ]   always last
```

Everything volatile sits after the breakpoint. That is not cosmetic: an early
version put the breakpoint two messages from the end, which is past the moving
part, and the provider answered every single request with a miss while the
memory's own prefix was byte-identical 29 messages deep. The rule worked; the
mark was in the wrong place.

### With yait-aichain

```python
from yait_aichain import Model, Skill

r = mem.compose(question)
model = Model("claude-haiku-4-5",
              options={"cache_control": r["stable_upto"]})   # int, not bool
Skill(model=model, input={"messages": r["messages"]}).run()
```

`cache_control` accepts `True` (mark the second-to-last message — the right
guess only for an append-only array) or an integer index. Pass the index.

### With another provider

Whatever the mechanism, the rule is the same: the marker goes on
`messages[stable_upto]`, never later. If the SDK only supports a boolean or
marks the end automatically, you will get misses on every turn and no
indication why.

---

## When to rebuild, and why almost never

Rebuilding costs a cache write and starts paying back only if the subject lasts.
The arithmetic:

```
rebuilding pays after  N = 11.5 / f  turns,  where the array is f budgets over
```

Against that: subjects last about **five turns** (median over 960 measured
segments), so at any moment two or three remain. For a rebuild to pay back in
three turns the array would have to be nearly five budgets wide.

And the overshoot does not accumulate, because a subject change *is* a rebuild
— it happens anyway, for free, and clears whatever had piled up:

| turn length | growth over 5 turns | as share of a 20 000 budget | rebuild pays back after |
|---|---|---|---|
| 138 chars (LoCoMo) | 690 | 3.5 % | never |
| 400 chars (chat) | 2 000 | 10 % | never |
| 1 000 chars (work) | 5 000 | 25 % | 46 turns |
| 2 500 chars (coding) | 12 500 | 63 % | 18 turns |

Even in the worst column the subject ends long before a rebuild would earn
itself. **Grow, and leave the prefix alone.**

### The ceiling is not measured

`ceiling=4.0` forces a rebuild when the array reaches four budgets. Money is
not the reason — the table above shows the economics never bind. It exists for
the two limits that are not economic: the model's context window, and the point
where a long context starts costing accuracy.

Where that second point is has not been measured here. What *was* measured:
10 000 against 20 000 characters made no difference to answer correctness at
all (+0.0, interval −3.2 to +3.2). So the degradation, wherever it starts, is
past two budgets. Four is a guess, and is written down as one.

---

## The cache is not free forever

The provider's cache expires after minutes of silence. It refreshes on every
read, so an active conversation never goes cold — but a user who steps away for
an hour pays full price on their next turn.

**This is the largest unmeasured risk in the whole design.** The entire cost
argument rests on one live measurement of thirty consecutive turns. How often
real conversations fall outside that window is not something a benchmark can
answer; only usage can.

---

## Checking it yourself

```python
r = mem.compose(question)
usage = send(r["messages"], cache_at=r["stable_upto"])
print(usage.cache_read_tokens, usage.cache_write_tokens)
```

Reads should be zero on the first turn and substantial from the second onward.
If they stay at zero, in order of likelihood: the breakpoint is being placed
past `stable_upto`; the prefix is below the provider's minimum cacheable size
(2 048 tokens on Haiku, 1 024 on Sonnet — a small budget will never cache); or
the selection is being rebuilt every turn, which `stats["reselects"]` will show.

The bench in `eval/run_rule3.py` does exactly this against a live API and
prints the three conditions side by side.

# byheart documentation

Start with the project [README](../README.md) for what byheart is and a working
example. These five pages go deeper, in the order most people need them.

| | |
|---|---|
| [api.md](api.md) | Every parameter, every method, every key `compose()` returns, and the three injection points. |
| [prompt-cache.md](prompt-cache.md) | The part that pays for the library: `stable_upto`, how to wire it to a provider, and the arithmetic of when to rebuild. |
| [concepts.md](concepts.md) | Turns, units, budget, and the four rules — each with the measurement that put it there. |
| [external-sources.md](external-sources.md) | Consulting a document corpus alongside the conversation: the contract, the comparison rule, and where the trust boundary sits. |
| [benchmarks.md](benchmarks.md) | Every number and how to reproduce it. Also the limits, and everything that was built and refuted. |

A note on how these are written: claims carry their numbers, and defaults that
were guessed say so. Where something was measured and turned out not to work,
it is here too — a library that only documents its successes is one you cannot
reason about.

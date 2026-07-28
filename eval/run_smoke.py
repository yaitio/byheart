"""
One or two real questions per scenario, to run after anything is removed.

The package lost four things in an hour — the LLM segmenter, the embedding
layer, the provider glue, the reserved tail — each on the strength of a
measurement saying it contributed nothing. A measurement says what a thing is
worth. It does not say what else was quietly leaning on it: ``Memory.segment()``
sat broken for hours because no test called it and every bench supplied by hand
the thing it produced.

So this walks every scenario the benches cover, with one or two questions whose
answers are known, and reports pass or fail per scenario instead of a rate. It
is not a measurement and cannot stand in for one — two questions decide nothing
about accuracy. It decides whether the machinery still turns.

    conversation            a question the conversation answers
    with corpus       the same, with an unrelated corpus connected
    external           a question only the corpus answers, asked mid-conversation
    ceiling           the same question with no conversation at all
    null              a question neither source can answer
    vs plain RAG      one flat index over both, same budget
    cache             three live turns, read from the provider's own counters
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters import aichain
from locomo_units import bank_segment, load as load_locomo
from mhrag import Source, load_corpus, load_queries
from run_jscore import JUDGE, SCORED, THEIR_PROMPT, extract_label

from yait_byheart import Memory
from yait_byheart.memory import BM25

BUDGET = int(os.environ.get("BUDGET", 10000))
_ok, _bad = [], []


def check(name, condition, detail=""):
    (_ok if condition else _bad).append(name)
    print(f"[{'  ok  ' if condition else ' FAIL'}] {name}"
          + (f"\n         {detail}" if detail else ""))


def ask(model, judge, ctx, question, gold, date):
    prompt = THEIR_PROMPT.format(context=ctx, question=question,
                                 reference_date=date)
    ans = str(model([{"role": "user", "parts": [{"type": "text", "text": prompt}]}]))
    verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                "text": JUDGE.format(question=question, answer=gold,
                                     response=ans)}]}]))
    return extract_label(verdict), ans.strip().replace("\n", " ")[:88]


def ctx_of(result):
    return "\n\n".join(p["text"] for msg in result["messages"][:-1]
                       for p in msg["parts"])


def main():
    t0 = time.monotonic()
    model = aichain(os.environ.get("MODEL", "claude-haiku-4-5"), temperature=0.0)
    judge = aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                    temperature=0.0)

    convs = load_locomo(10)
    turns = convs[0]["turns"]
    date = turns[0].get("date", "2023")
    src = Source(load_corpus())
    pool_texts = [c["text"] for c in src.pool]
    by_type = load_queries()

    def memory(with_src, budget=BUDGET):
        m = Memory(budget=budget, external=src if with_src else None)
        for t in turns:
            m.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                     t["text"], when=t.get("date", ""))
        return m

    # ── the machinery, before spending anything ──────────────────────
    m = memory(False)
    check("chunking without a model", len(m.bounds) > 1,
          f"{len(m.bounds)} boundaries, model calls {m.stats['segment_calls']}")
    r = m.compose("what did we discuss about the hike?")
    check("assembly past the budget", r["mode"] == "assembled" and r["selected"] > 0,
          f"mode {r['mode']}, selected {r.get('selected')} of {r.get('of_units')}")
    dated = sum(1 for t in m.turns if t["shown"] != t["text"])
    check("relative dates resolved", dated > 0, f"{dated} turns")
    check("the query is last",
          r["messages"][-1]["parts"][0]["text"] == "what did we discuss about the hike?")
    check("stable prefix is declared", r["stable_upto"] >= 0,
          f"stable_upto={r['stable_upto']} of {len(r['messages'])} messages")

    loco = [q for q in convs[0]["qa"] if q.get("category") in SCORED][:2]
    mh = by_type["inference_query"][:1] + by_type["comparison_query"][:1]
    print()

    # ── conversation, no corpus ─────────────────────────────────────────────
    mem = memory(False)
    for q in loco:
        ok, ans = ask(model, judge, ctx_of(mem.compose(q["question"])),
                      q["question"], str(q["answer"]), date)
        check(f"conversation: {q['question'][:42]}", ok, ans)

    # ── conversation, with the corpus connected ─────────────────────────
    mem = memory(True)
    q = loco[0]
    ok, ans = ask(model, judge, ctx_of(mem.compose(q["question"])),
                  q["question"], str(q["answer"]), date)
    check(f"conversation with corpus: {q['question'][:34]}", ok, ans)

    # ── external questions inside the conversation ──────────────────────
    #
    # Two questions, and the bar is that one of them lands. MultiHop questions
    # need two to four articles at once and are answered correctly 64.6 % of
    # the time when everything works, so demanding both would fail this run
    # about one time in eight for no reason at all — a check that cries wolf
    # gets ignored, which is worse than not having it. What is demanded of
    # both is that the corpus was consulted: that part is machinery.
    hits = 0
    for q in mh:
        res = mem.compose(q["query"])
        mixed = any("external sources" in p["text"]
                    for msg in res["messages"] for p in msg["parts"])
        ok, ans = ask(model, judge, ctx_of(res), q["query"], str(q["answer"]), date)
        hits += int(ok)
        check(f"corpus mixed in for '{str(q['answer'])[:22]}'", mixed,
              f"{'answer correct' if ok else 'answer wrong'}: {ans}")
    check("at least one external question answered correctly", hits >= 1,
          f"{hits} of {len(mh)}")

    # ── ceiling: an empty memory, corpus only ───────────────────────────
    empty = Memory(budget=BUDGET, external=src)
    q = mh[0]
    ok, ans = ask(model, judge, ctx_of(empty.compose(q["query"])),
                  q["query"], str(q["answer"]), date)
    check(f"ceiling, empty memory: '{str(q['answer'])[:22]}'", ok, ans)

    # ── null: the answer exists nowhere ─────────────────────────────────
    q = by_type["null_query"][0]
    ok, ans = ask(model, judge, ctx_of(mem.compose(q["query"])),
                  q["query"], str(q["answer"]), date)
    check("null: must refuse", ok, ans)

    # ── flat RAG on the same question ───────────────────────────────────
    docs = [u["text"] for u in bank_segment(turns, sorted(memory(False).bounds))] \
        + pool_texts
    flat = BM25().fit(docs)
    q = loco[0]
    out, used = [], 0
    for i in flat.rank(q["question"]):
        if used + len(docs[i]) > BUDGET and out:
            break
        out.append(docs[i]); used += len(docs[i])
    ok_rag, a_rag = ask(model, judge, "\n\n".join(out), q["question"],
                        str(q["answer"]), date)
    check("flat RAG completed on the same question", True,
          f"{'correct' if ok_rag else 'WRONG'}: {a_rag[:66]}")

    # ── cache: three consecutive live turns ─────────────────────────────
    from yait_aichain import Model, Skill
    big = Memory(budget=24_000)
    for t in turns[:150]:
        big.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                   t["text"], when=t.get("date", ""))
    reads = []
    for t in turns[150:153]:
        big.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                   t["text"], when=t.get("date", ""))
        res = big.compose(t["text"])
        sk = Skill(model=Model("claude-haiku-4-5",
                               options={"temperature": 0.0, "max_tokens": 8,
                                        "cache_control": res["stable_upto"]}),
                   input={"messages": res["messages"]})
        sk.run()
        reads.append(sk.last_usage.cache_read_tokens)
    check("the cache reads from the second turn on", reads[-1] > 0,
          f"reads per turn: {reads}")

    print(f"\n{'='*68}\npassed {len(_ok)}, failed {len(_bad)}")
    for n in _bad:
        print(f"  FAIL: {n}")
    print(f"time {(time.monotonic()-t0)/60:.1f} min")
    return 1 if _bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

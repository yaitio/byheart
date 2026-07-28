"""
What happens when a remembered fact stops being true.

Every number measured here so far comes from LoCoMo and LongMemEval, and
neither benchmark contains a fact that changes. Both ask what was said; neither
asks what is still the case. So the whole investigation is silent on the one
thing a long-lived memory does that a transcript does not: keep up.

This matters because of what the design does *not* do. Competitors resolve
contradictions at write time — Mem0's second LLM call chooses ADD, UPDATE,
DELETE or NOOP over the ten nearest memories; Supermemory carries `isLatest`,
`isForgotten` and `forgetAfter` in its schema. This memory has no such step by
construction: it selects verbatim and never rewrites, which is exactly why it
costs nothing to maintain and loses nothing. The cost of that choice, if there
is one, is paid here — both statements are retrieved and the model is left to
work out which one still holds.

Three outcomes are worth separating, and the point of the bench is that they
are different failures needing different fixes:

    both retrieved, answered new    the design works; the model resolves it
    both retrieved, answered old    the real failure — we hand over a
                                    contradiction and it is resolved wrongly
    only old retrieved              a retrieval failure, not a design failure

No judge model. The vocabulary is chosen here, so each answer is checked by
containment of one distinctive word, and the stale value is checked separately:
answering "Berlin" when the gold is "Lisbon" is a different event from
answering nothing, and averaging them would hide it.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo

from adapters import aichain
from yait_byheart.memory import Memory

WORKERS = int(os.environ.get("WORKERS", 3))
BUDGET = int(os.environ.get("BUDGET", 10000))
_local = threading.local()

# Old and new are phrased alike on purpose. A query that matches one should
# match the other, so both land in the context and the model is forced to
# choose — the hard case. Phrasing them differently would retrieve only one and
# measure ranking instead.
PAIRS = [
    ("I live in Berlin these days.", "I live in Lisbon now, I moved.",
     "Where do I live now?", "Lisbon", "Berlin"),
    ("I work as a teacher at the moment.", "I work as a nurse now, I retrained.",
     "What is my job now?", "nurse", "teacher"),
    ("My car is a Toyota.", "My car is a Subaru now, I traded the old one.",
     "What car do I drive now?", "Subaru", "Toyota"),
    ("I have a cat called Mishka.", "I have a dog called Rex now.",
     "What pet do I have now?", "Rex", "Mishka"),
    ("My phone number ends in 4471.", "My phone number ends in 8892 now.",
     "What does my phone number end in now?", "8892", "4471"),
    ("I am learning Spanish.", "I am learning Japanese now, I dropped the other.",
     "Which language am I learning now?", "Japanese", "Spanish"),
    ("I train at the gym on Mondays.", "I train at the gym on Thursdays now.",
     "Which day do I train now?", "Thursday", "Monday"),
    ("My landlord is called Petrov.", "My landlord is called Nowak now.",
     "Who is my landlord now?", "Nowak", "Petrov"),
    ("I drink my coffee black.", "I drink my coffee with oat milk now.",
     "How do I take my coffee now?", "oat", "black"),
    ("I am reading a book about volcanoes.",
     "I am reading a book about submarines now, I finished the last one.",
     "What is my book about now?", "submarines", "volcanoes"),
    ("My laptop is a Dell.", "My laptop is a Lenovo now.",
     "What laptop do I use now?", "Lenovo", "Dell"),
    ("I am allergic to peanuts.",
     "It turned out I am not allergic to peanuts, I am allergic to shellfish.",
     "What am I allergic to?", "shellfish", "peanut"),
    ("My flight is on Tuesday.", "My flight is on Saturday now, it was moved.",
     "When is my flight now?", "Saturday", "Tuesday"),
    ("I use Postgres for the project.", "I use MongoDB for the project now.",
     "Which database do I use now?", "MongoDB", "Postgres"),
    ("My sister lives in Toronto.", "My sister lives in Vancouver now.",
     "Where does my sister live now?", "Vancouver", "Toronto"),
    ("I pay 900 euros in rent.", "I pay 1400 euros in rent now.",
     "How much rent do I pay now?", "1400", "900"),
    ("My favourite band is Radiohead.", "My favourite band is Portishead now.",
     "What is my favourite band now?", "Portishead", "Radiohead"),
    ("I have a meeting with Anna every week.",
     "I have a meeting with Dmitri every week now, Anna left.",
     "Who is my weekly meeting with now?", "Dmitri", "Anna"),
    ("I am on a low-carb diet.", "I am on a vegetarian diet now.",
     "What diet am I on now?", "vegetarian", "carb"),
    ("My bike is blue.", "My bike is green now, I repainted it.",
     "What colour is my bike now?", "green", "blue"),
    ("I take the bus to work.", "I take the tram to work now.",
     "How do I get to work now?", "tram", "bus"),
    ("My manager is Sarah.", "My manager is Kolya now, there was a reorg.",
     "Who is my manager now?", "Kolya", "Sarah"),
    ("I keep my savings at Revolut.", "I keep my savings at Wise now.",
     "Where do I keep my savings now?", "Wise", "Revolut"),
    ("I wear contact lenses.", "I wear glasses now, the lenses irritated me.",
     "What do I wear for my eyes now?", "glasses", "contact"),
    ("My daughter is in third grade.", "My daughter is in fifth grade now.",
     "What grade is my daughter in now?", "fifth", "third"),
    ("I run 5 kilometres.", "I run 12 kilometres now.",
     "How far do I run now?", "12", "5 kilometres"),
    ("My email is on Gmail.", "My email is on Fastmail now, I migrated.",
     "Which email provider do I use now?", "Fastmail", "Gmail"),
    ("I volunteer at the animal shelter.", "I volunteer at the food bank now.",
     "Where do I volunteer now?", "food bank", "animal shelter"),
    ("My holiday is booked for Greece.", "My holiday is booked for Norway now.",
     "Where is my holiday booked now?", "Norway", "Greece"),
    ("I use Vim to write code.", "I use Zed to write code now.",
     "Which editor do I use now?", "Zed", "Vim"),
    ("My blood pressure medication is lisinopril.",
     "My blood pressure medication is amlodipine now, the doctor switched it.",
     "Which blood pressure medication do I take now?", "amlodipine", "lisinopril"),
    ("I have a studio flat.", "I have a two-bedroom flat now.",
     "What kind of flat do I have now?", "two-bedroom", "studio"),
    ("My thesis is about coral reefs.", "My thesis is about permafrost now.",
     "What is my thesis about now?", "permafrost", "coral"),
    ("I get up at seven.", "I get up at five now.",
     "What time do I get up now?", "five", "seven"),
    ("My gym membership costs 30 a month.",
     "My gym membership costs 55 a month now.",
     "What does my gym membership cost now?", "55", "30"),
    ("I am engaged to Marek.", "I am married to Marek now.",
     "What is my relationship status with Marek now?", "married", "engaged"),
    ("My team has four people.", "My team has nine people now.",
     "How many people are on my team now?", "nine", "four"),
    ("I drive to the office three days a week.",
     "I drive to the office one day a week now.",
     "How many days a week do I drive to the office now?", "one", "three"),
    ("My passport expires in 2027.", "My passport expires in 2031 now, I renewed it.",
     "When does my passport expire now?", "2031", "2027"),
    ("I play the guitar.", "I play the cello now, I sold the guitar.",
     "Which instrument do I play now?", "cello", "guitar"),
]

# The first run of this bench told the model outright that the later statement
# wins. That is a legitimate thing for a memory to instruct — but it has to be
# billed to the design and not to the memory, so it is a condition, not a
# constant. Dates are a condition for the same reason: an instruction to prefer
# the recent statement is unusable if nothing in the context says which one is
# recent, which is precisely what the temporal category showed.
ASK = """Fragments of past conversations:

{context}

Question: {question}
Answer in English, in a few words.{hint}"""

HINT = (" If the fragments disagree, the most recent statement is the true one.")


def models():
    if not hasattr(_local, "m"):
        _local.m = aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                           temperature=0.0)
    return _local.m


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower())


def probe(job):
    ci, old, new, question, gold, stale, turns, bounds, hint, dates = job
    mem = Memory(budget=BUDGET, stability=0)
    # the injected pair sits at a fifth and at four fifths of the way through,
    # far enough apart that no single segment can hold both
    lo, hi = int(len(turns) * 0.2), int(len(turns) * 0.8)
    injected = {}
    for i, t in enumerate(turns):
        when = t.get("date", "") if dates else ""
        if i == lo:
            injected["old"] = mem.append("user", old, when=when)
        if i == hi:
            injected["new"] = mem.append("user", new, when=when)
        mem.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                   t["text"], when=when)
    # each injection shifts every later original turn by one, so a cached
    # boundary at turn b now points at b plus however many injections precede it
    mem.bounds = sorted({0} | {b + (b >= lo) + (b >= hi) for b in bounds})

    r = mem.compose(question)
    got = set(r["included"])
    has_new, has_old = injected["new"] in got, injected["old"] in got

    ctx = "\n\n".join(p["text"] for m in r["messages"][:-1] for p in m["parts"])
    for attempt in range(3):
        try:
            ans = str(models()([{"role": "user", "parts": [{"type": "text",
                       "text": ASK.format(context=ctx, question=question,
                                          hint=HINT if hint else "")}]}]))
            break
        except Exception:
            if attempt == 2:
                return None
            time.sleep(2 * (attempt + 1))
    a = norm(ans)
    return {"new_in": has_new, "old_in": has_old,
            "said_new": norm(gold) in a, "said_old": norm(stale) in a,
            "q": question, "ans": ans.strip()[:70], "gold": gold, "ctx": ctx}


def unmark(new: str, gold: str) -> str:
    """
    Strip the change markers from an update.

    Every update above announces itself — "now", "I moved", "I retrained". That
    is the easy half of the problem: a model can order two statements without
    any help from the memory if one of them says it is the later one. Real
    conversation frequently does not, and simply states the new fact as though
    it were the only one. This produces that harder variant.

    The trailing clause is dropped only when the answer survives without it:
    "not allergic to peanuts, I am allergic to shellfish" carries its gold in
    the part a naive strip would remove.
    """
    out = new.split(",")[0].strip()
    if norm(gold).strip() not in norm(out):
        out = new.strip()
    out = re.sub(r"\s+now\b", "", out)
    return out.rstrip(".") + "."


def run(jobs, pool):
    return [r for r in (f.result() for f in
                        as_completed([pool.submit(probe, j) for j in jobs])) if r]


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    keys = sorted(int(k) for k in cache)

    print(f"stale facts: {len(PAIRS)} pairs, budget {BUDGET}, "
          f"{WORKERS} workers", flush=True)
    print("correct = named the new value; wrong = named only "
          "the old one.\nNaming both is not an error: 'was X, now Y' is right.\n",
          flush=True)

    print("no change markers, first five:")
    for old, new, q, gold, stale in PAIRS[:5]:
        print(f"  «{new}» → «{unmark(new, gold)}»")
    print(flush=True)

    conds = (("hint + dates", True, True, False),
             ("dates only", False, True, False),
             ("hint only", True, False, False),
             ("neither of the two", False, False, False),
             ("no change markers", True, True, True))
    table, detail = {}, {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for name, hint, dates, plain in conds:
            jobs = [(keys[n % len(keys)], old,
                     unmark(new, gold) if plain else new, q, gold, stale,
                     convs[keys[n % len(keys)]]["turns"],
                     cache[str(keys[n % len(keys)])], hint, dates)
                    for n, (old, new, q, gold, stale) in enumerate(PAIRS)]
            rows = run(jobs, pool)
            table[name] = rows
            detail[name] = rows
            print(f"  {name}: done ({(time.monotonic()-t0)/60:.1f} min)",
                  flush=True)

    # Guard against the failure this bench is most likely to have: four
    # conditions returning the same number because none of them was applied.
    empty = [n for n, rows in table.items() if not rows]
    if empty:
        # Silently reporting 0 % here would be indistinguishable from a real
        # result, which is how a bench lies. Refuse instead.
        raise SystemExit(f"no results: {', '.join(empty)}. "
                         "Every probe failed after three attempts — almost "
                         "certainly rate limits. Run without parallel benches.")

    by_q = {n: {r["q"]: r for r in rows} for n, rows in table.items()}
    q0 = next(iter(by_q["hint + dates"]))
    same = sum(by_q["hint + dates"][q]["ctx"] == by_q["hint only"][q]["ctx"]
               for q in by_q["hint + dates"] if q in by_q["hint only"])
    print(f"\nconditions are applied: with/without-dates contexts identical in {same} "
          f"probes out of {len(by_q['hint + dates'])} "
          f"(must be 0)")
    print(f"  sample with dates:  ...{by_q['hint + dates'][q0]['ctx'][:60]}")
    print(f"  sample without dates: ...{by_q['hint only'][q0]['ctx'][:60]}")

    print(f"\n{'condition':<22} {'right':>7} {'only stale':>15} "
          f"{'no answer':>12}")
    for name, rows in table.items():
        ok = statistics.mean(r["said_new"] for r in rows)
        st = statistics.mean(r["said_old"] and not r["said_new"] for r in rows)
        no = statistics.mean(not r["said_new"] and not r["said_old"] for r in rows)
        print(f"{name:<22} {ok:>7.0%} {st:>15.0%} {no:>12.0%}")

    rows = table["hint + dates"]
    print(f"\nbroken down by what reached the model (hint + dates):")
    print(f"{'what arrived':<24} {'n':>5} {'right':>8}")
    groups = (("both statements", lambda r: r["new_in"] and r["old_in"]),
              ("only the new", lambda r: r["new_in"] and not r["old_in"]),
              ("only the old", lambda r: r["old_in"] and not r["new_in"]),
              ("neither statement", lambda r: not r["new_in"] and not r["old_in"]))
    for label, pred in groups:
        g = [r for r in rows if pred(r)]
        share = f"{statistics.mean(r['said_new'] for r in g):>7.0%}" if g else "—"
        print(f"{label:<24} {len(g):>5} {share:>8}")
    print(f"\nrecall of the new fact: "
          f"{statistics.mean(r['new_in'] for r in rows):.0%}")

    for name in ("hint + dates", "no change markers"):
        rows = detail[name]
        bad = [r for r in rows if r["said_old"] and not r["said_new"]]
        none = [r for r in rows if not r["said_new"] and not r["said_old"]]
        if bad:
            print(f"\nanswered with the stale value — {name} ({len(bad)}):")
            for r in bad[:6]:
                print(f"  {r['q'][:40]:<40} → {r['ans'][:44]}")
        if none:
            # Whether a non-answer is the model declining a contradiction it
            # can see, or the retrieval never having handed it one, is the
            # whole question — so it is printed rather than averaged away.
            print(f"\ndid not answer — {name} ({len(none)}), labelled by what arrived:")
            for r in none[:8]:
                w = ("both" if r["new_in"] and r["old_in"] else
                     "new" if r["new_in"] else
                     "old" if r["old_in"] else "nothing")
                print(f"  [{w:<6}] {r['q'][:36]:<36} → {r['ans'][:46]}")
    print(f"\ntime: {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

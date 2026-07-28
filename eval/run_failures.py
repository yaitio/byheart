"""
Why the wrong answers are wrong.

The scored runs report a rate and nothing else, which is enough to compare
against a published number and useless for improving anything. 68.8 % on
temporal questions could mean the evidence never arrived, or that it arrived
and was misread, and those are opposite problems with opposite fixes — one is
retrieval, the other is what the context says about time.

So every failure here is classified before it is read, by the one thing that
separates those cases: did the turns annotated as holding the answer reach the
model at all.

    search      the evidence was not in the context; the model could not have
                answered and the failure belongs to retrieval
    reasoning   the evidence was there and the answer is still wrong; the
                failure belongs to how the context is presented or read

The judge's own reasoning is kept too, because the third possibility is that
the answer was right and the judge disagreed, and a rate cannot show that.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo_units import load as load_locomo
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, THEIR_PROMPT, extract_label

from adapters import aichain
from yait_byheart.memory import Memory

WORKERS = int(os.environ.get("WORKERS", 2))
BUDGET = int(os.environ.get("BUDGET", 10000))
PER_CAT = int(os.environ.get("PER_CAT", 40))
SHOW = int(os.environ.get("SHOW", 3))
CAP = int(os.environ.get("CAP", 30))
OUT = Path(os.environ.get("OUT", "/tmp/failures.json"))
_local = threading.local()


def models():
    if not hasattr(_local, "m"):
        _local.m = (aichain(os.environ.get("MODEL", "claude-haiku-4-5"),
                            temperature=0.0),
                    aichain(os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6"),
                            temperature=0.0))
    return _local.m


def probe(job):
    q, ctx, date, recall, evidence = job
    model, judge = models()
    prompt = THEIR_PROMPT.format(context=ctx, question=q["question"],
                                 reference_date=date)
    for attempt in range(3):
        try:
            ans = str(model([{"role": "user",
                              "parts": [{"type": "text", "text": prompt}]}]))
            verdict = str(judge([{"role": "user", "parts": [{"type": "text",
                        "text": JUDGE.format(question=q["question"],
                                             answer=q["answer"], response=ans)}]}]))
            break
        except Exception:
            if attempt == 2:
                return None
            time.sleep(2 * (attempt + 1))
    reason = ""
    m = re.search(r'"reasoning"\s*:\s*"(.*?)"', verdict, re.S)
    if m:
        reason = m.group(1)
    # Whether the gold answer is in the evidence word for word. It separates
    # two failures that look identical in a score: the answer was there and
    # was not read, or the answer was never stated and had to be inferred.
    gold = str(q["answer"])
    words = [w for w in re.findall(r"\w+", gold.lower()) if len(w) > 3]
    ev = evidence.lower()
    literal = (sum(w in ev for w in words) / len(words)) if words else None

    return {"cat": CATEGORY_NAMES[q["category"]], "q": q["question"],
            "gold": gold, "ans": ans.strip(), "ok": extract_label(verdict),
            "recall": recall, "reason": reason.strip(),
            "literal": literal, "evidence": evidence}


def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    rng = __import__("random").Random(11)

    jobs = []
    picked = {c: 0 for c in SCORED}
    for ci in sorted(int(k) for k in cache):
        c = convs[ci]
        turns = c["turns"]
        by_id = {t["id"]: t["text"] for t in turns}
        mem = Memory(budget=BUDGET, stability=0)
        for t in turns:
            mem.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                       t["text"], when=t.get("date", ""))
        mem.bounds = sorted({0} | set(cache[str(ci)]))
        date = turns[0].get("date", "2023")

        pool = [q for q in c["qa"] if q.get("category") in SCORED]
        rng.shuffle(pool)
        for q in pool:
            cat = q["category"]
            if picked[cat] >= PER_CAT:
                continue
            r = mem.compose(q["question"])
            got = {turns[i]["id"] for i in r["included"] if i < len(turns)}
            need = set(q.get("evidence") or [])
            recall = len(need & got) / len(need) if need else None
            ctx = "\n\n".join(p["text"] for m in r["messages"][:-1]
                              for p in m["parts"])
            # Kept whole. The first version clipped each evidence turn to 150
            # characters, and the clipped tail was where the answer lived —
            # "a cup with a dog face on it", "Trans Lives Matter" — so three
            # single-hop failures could not be diagnosed at all.
            ev = "\n     | ".join(by_id.get(e, "?") for e in sorted(need))
            jobs.append((q, ctx, date, recall, ev))
            picked[cat] += 1

    # Stop as soon as each category has enough failures to read. The rates are
    # already measured; what is wanted here is examples, and running the rest
    # of the corpus to collect more of them is spend with no question attached.
    print(f"failure inspection: seeking {SHOW} per category, "
          f"budget {BUDGET:,}, cap {CAP} probes per category", flush=True)

    rows: list = []
    dead = 0
    for cat in sorted(SCORED):
        name = CATEGORY_NAMES[cat]
        pool_jobs = [j for j in jobs if j[0]["category"] == cat][:CAP]
        found, tried = 0, 0
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for i in range(0, len(pool_jobs), WORKERS):
                batch = [pool.submit(probe, j)
                         for j in pool_jobs[i:i + WORKERS]]
                for f in batch:
                    r = f.result()
                    tried += 1
                    if not r:
                        dead += 1
                        continue
                    rows.append(r)
                    found += int(not r["ok"])
                if found >= SHOW:
                    break
        print(f"  {name:<13} {found} failures in {tried} probes"
              + (f", {dead} unanswered" if dead else "")
              + f"  ({(time.monotonic()-t0)/60:.1f} min)", flush=True)

    # An outage must not read as a finding. "0 failures in 30 probes" is what a
    # perfect score looks like and also what a dead API looks like, and the
    # first version of this printed exactly that after 120 consecutive
    # InsufficientCreditsError.
    if not rows:
        raise SystemExit(
            f"\nnot a single question completed ({dead} calls unanswered). "
            "That is not a result — it is an API outage. Check credits and retry.")
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    bad = [r for r in rows if not r["ok"]]
    print(f"\ncompleted {len(rows)}, failed {len(bad)} "
          f"({len(bad)/len(rows):.0%})" + (f", unanswered {dead}" if dead else ""))

    print(f"\n{'category':<14} {'failed':>9} {'search':>8} {'reason.':>9} "
          f"{'no labels':>13}")
    for cat in sorted({r['cat'] for r in rows}):
        g = [r for r in bad if r["cat"] == cat]
        lost = [r for r in g if r["recall"] is not None and r["recall"] < 0.5]
        think = [r for r in g if r["recall"] is not None and r["recall"] >= 0.5]
        none = [r for r in g if r["recall"] is None]
        tot = len([r for r in rows if r["cat"] == cat])
        print(f"{cat:<14} {len(g):>4}/{tot:<4} {len(lost):>8} {len(think):>9} "
              f"{len(none):>13}")

    for cat in sorted({r['cat'] for r in rows}):
        g = [r for r in bad if r["cat"] == cat][:SHOW]
        if not g:
            continue
        print(f"\n{'='*72}\n{cat.upper()}")
        for r in g:
            kind = ("no labels" if r["recall"] is None else
                    "SEARCH" if r["recall"] < 0.5 else "REASONING")
            rec = "—" if r["recall"] is None else f'{r["recall"]:.0%}'
            lit = "—" if r.get("literal") is None else f'{r["literal"]:.0%}'
            print(f"\n  [{kind}] evidence recall: {rec}, "
                  f"gold verbatim in evidence: {lit}")
            print(f"  question:  {r['q']}")
            print(f"  gold:  {r['gold'][:180]}")
            print(f"  answer:   {r['ans'][:220]}")
            if r["reason"]:
                print(f"  judge:   {r['reason'][:180]}")
            if r["evidence"]:
                print(f"  evidence: {r['evidence'][:900]}")
    print(f"\ndetails in {OUT}")
    print(f"time: {(time.monotonic()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

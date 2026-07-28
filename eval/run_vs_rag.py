"""
The memory against plain RAG, on the same mixed task.

Plain RAG is what a system does when it does not distinguish its sources: put
the conversation and the corpus into one index, retrieve the top pieces for the
question, fill the budget, answer. No notion that some of the material is a
conversation with a history and some is a document collection; no rule about
when outside knowledge is worth adding; no recent window.

The memory does the opposite: the conversation is the memory, the corpus is
consulted, and outside material is included only when it beats what the
conversation itself turned up.

Both get the same budget, the same model, the same judge, the same prompt, and
the same three kinds of question — one answerable from the conversation, one
from the corpus, one from neither. Whatever the rules are worth, it is the
difference between these two columns.
"""
import json, math, os, re, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench
from locomo_units import load as load_locomo, bank_segment
from mhrag import Source, load_corpus, load_queries
from run_jscore import CATEGORY_NAMES, JUDGE, SCORED, THEIR_PROMPT, extract_label
from run_steps import stratified
from adapters import aichain
from yait_byheart.memory import BM25, Memory

BUDGET = int(os.environ.get("BUDGET", 10000))
N_LOCO, N_MH, N_NULL = 60, 60, 60
_l = threading.local()

def models():
    if not hasattr(_l, "m"):
        _l.m = (aichain("claude-haiku-4-5", temperature=0.0),
                aichain("claude-sonnet-4-6", temperature=0.0))
    return _l.m

def one(job):
    cond, kind, q, gold, ctx, date = job
    model, judge = models()
    p = THEIR_PROMPT.format(context=ctx, question=q, reference_date=date)
    for a in range(3):
        try:
            ans = str(model([{"role":"user","parts":[{"type":"text","text":p}]}]))
            v = str(judge([{"role":"user","parts":[{"type":"text","text":
                JUDGE.format(question=q, answer=gold, response=ans)}]}]))
            return {"cond": cond, "kind": kind, "q": q, "gold": gold,
                    "ans": ans.strip(), "ok": extract_label(v),
                    "chars": len(ctx), "err": None}
        except Exception as e:
            if a == 2: return {"cond": cond, "kind": kind, "q": q, "ok": None,
                               "err": type(e).__name__}
            time.sleep(2*(a+1))

def main():
    t0 = time.monotonic()
    cache = json.loads(Path("/tmp/locomo_segments.json").read_text())
    convs = load_locomo(10)
    pool = load_corpus()
    src = Source(pool)
    by_type = load_queries()
    host = sorted(int(k) for k in cache)[0]
    date = convs[host]["turns"][0].get("date", "2023")

    # ── plain RAG: one flat index over conversation segments and news ──
    flat = {}
    for ci in sorted(int(k) for k in cache):
        segs = [u["text"] for u in bank_segment(convs[ci]["turns"], cache[str(ci)])]
        docs = segs + [c["text"] for c in pool]
        flat[ci] = (BM25().fit(docs), docs)

    def rag(ci, query):
        idx, docs = flat[ci]
        out, used = [], 0
        for i in idx.rank(query):
            if used + len(docs[i]) > BUDGET and out:
                break
            out.append(docs[i]); used += len(docs[i])
        return "\n\n".join(out)

    # ── the memory: conversation inside, corpus consulted ──
    mems = {}
    for ci in sorted(int(k) for k in cache):
        turns = convs[ci]["turns"]
        m = Memory(budget=BUDGET, stability=0,
                   external=src, external_share=0.3)
        for t in turns:
            m.append("user" if t["speaker"] == turns[0]["speaker"] else "assistant",
                     t["text"], when=t.get("date",""))
        # Free chunking, not the cached LLM boundaries: measured equal
        # on 385 paired questions (-0.5 pp, 0.3 sigma), and it is the
        # configuration a user actually gets — no model call at ingest.
        # m.bounds = sorted({0} | set(cache[str(ci)]))
        mems[ci] = m

    def mem_ctx(ci, query):
        r = mems[ci].compose(query)
        return "\n\n".join(p["text"] for msg in r["messages"][:-1]
                           for p in msg["parts"])

    by_cat = {}
    for ci in sorted(int(k) for k in cache):
        for q in convs[ci]["qa"]:
            if q.get("category") in SCORED:
                by_cat.setdefault(CATEGORY_NAMES[q["category"]], []).append((ci, q))
    probes = [("conversation", ci, q["question"], str(q["answer"]))
              for ci, q in [i for _, i in stratified(by_cat)][:N_LOCO]]
    per = N_MH // 3
    for k in ("inference_query","comparison_query","temporal_query"):
        probes += [("corpus", host, q["query"], str(q["answer"]))
                   for q in by_type[k][:per]]
    probes += [("neither", host, q["query"], str(q["answer"]))
               for q in by_type["null_query"][:N_NULL]]

    jobs = []
    for kind, ci, q, gold in probes:
        jobs.append(("plain RAG", kind, q, gold, rag(ci, q), date))
        jobs.append(("this memory", kind, q, gold, mem_ctx(ci, q), date))

    avg = statistics.mean(len(j[4]) for j in jobs)/4
    bench.estimate(("claude-haiku-4-5", len(jobs), avg),
                   ("claude-sonnet-4-6", len(jobs), 400), cap=3.0)
    bench.preflight("claude-haiku-4-5", "claude-sonnet-4-6")

    tr = bench.Trace("/tmp/vs_rag.jsonl"); rows = []
    with bench.lock():
        with ThreadPoolExecutor(max_workers=6) as pool_:
            for n, f in enumerate(as_completed([pool_.submit(one, j) for j in jobs])):
                r = f.result(); tr.add(r, ok=r.get("err") is None)
                if r.get("ok") is not None: rows.append(r)
                if (n+1) % 100 == 0:
                    print(f"  {n+1}/{len(jobs)}  {(time.monotonic()-t0)/60:.1f} min",
                          flush=True)
    tr.close()

    by = {}
    for r in rows: by.setdefault((r["cond"], r["kind"]), {})[r["q"]] = r["ok"]
    print(f"\n{'questions':<16} {'plain RAG':>13} {'this memory':>13} "
          f"{'delta':>9} {'sigma':>6}")
    for kind in ("conversation", "corpus", "neither"):
        a = by.get(("plain RAG", kind), {}); b = by.get(("this memory", kind), {})
        common = set(a) & set(b)
        if not common: continue
        d = [int(b[q]) - int(a[q]) for q in common]
        m = statistics.mean(d); sd = statistics.stdev(d) if len(d)>1 else 0
        se = sd/math.sqrt(len(d)) if sd else 0
        print(f"{kind:<16} {statistics.mean(a[q] for q in common):>12.1%} "
              f"{statistics.mean(b[q] for q in common):>13.1%} "
              f"{m*100:>+8.1f} {(m/se if se else 0):>6.1f}")
    allq = [(k, q) for (c, k), v in by.items() if c == "plain RAG" for q in v]
    d = [int(by[("this memory", k)][q]) - int(by[("plain RAG", k)][q])
         for k, q in allq if q in by.get(("this memory", k), {})]
    m = statistics.mean(d); se = statistics.stdev(d)/math.sqrt(len(d))
    print(f"{'ALL TOGETHER':<16} {'':>12} {'':>13} {m*100:>+8.1f} {m/se:>6.1f}")
    print(f"\naverage context: RAG "
          f"{statistics.mean(r['chars'] for r in rows if r['cond']=='plain RAG'):,.0f}"
          f"  memory "
          f"{statistics.mean(r['chars'] for r in rows if r['cond']=='this memory'):,.0f}")
    print(f"time {(time.monotonic()-t0)/60:.1f} min; all in /tmp/vs_rag.jsonl")

if __name__ == "__main__":
    main()

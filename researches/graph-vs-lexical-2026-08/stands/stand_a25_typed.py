"""A2.5 — BM25 against the free-vocabulary graph against the typed graph.

One variable: the extraction schema. Same corpus, same model, same cap,
same controls. Kept verbatim as the record of the run."""
import sys, json, random, statistics, tempfile; sys.path.insert(0,"."); sys.path.insert(0,"eval")
from collections import Counter, defaultdict
from pathlib import Path
from bench import paired
from mhrag import load_corpus, load_queries
from stand_a1 import recall
from extract_mhrag_typed import REGISTRY
from yait_byheart import Corpus, Graph, Knowledge
UNITS=10

BRIDGES=("works_at","founded","member_of","succeeded_by","owns","acquired",
         "invested_in","partnered_with","plays_for","competed_against",
         "coached_by","located_in")
pool=load_corpus(); title_of={f"p{i}":p["title"] for i,p in enumerate(pool)}
tmp=Path(tempfile.mkdtemp()); store=Knowledge(tmp/"m.db")
store.add([{"text":p["text"],"source":f"p{i}"} for i,p in enumerate(pool)])
g_free=Graph("eval/data/mhrag.graph.jsonl")
TP=Path("eval/data/mhrag_typed.graph.jsonl")
if not TP.exists() or not TP.stat().st_size:
    TP.write_text(""); g_typed=Graph(TP)
    rows=[json.loads(l) for l in open("eval/data/mhrag_edges_typed.jsonl")]
    g_typed.add([e for r in rows for e in r["edges"]])
else: g_typed=Graph(TP)
rel=Counter(e["p"] for e in g_typed); off=[p for p in rel if p not in REGISTRY]
print(f"typed graph: {len(g_typed)} edges, {len(g_typed._nodes())} nodes, "
      f"{len(rel)} relation types")
print(f"  outside the registry: {len(off)} types, {sum(rel[p] for p in off)} edges  "
      f"→  {'' if len(rel)<=50 else ' '}")
print(f"  untyped, for comparison: {len(g_free)} edges, "
      f"{len(g_free._nodes())} nodes, {len(Counter(e['p'] for e in g_free))} types")
ents=Counter()
for e in g_typed: ents[e["s"]]+=1; ents[e["o"]]+=1
print(f"  bridge nodes (in >1 edge): {sum(1 for v in ents.values() if v>1)}"
      f" of {len(ents)}\n", flush=True)

qs=[q for q in load_queries()["inference_query"]
    if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
def titles(rows,n=UNITS):
    out=[]
    for r in rows:
        t=title_of.get(r["source"] if isinstance(r,dict) else r)
        if t and t not in out: out.append(t)
        if len(out)>=n: break
    return out
def mk(c):
    def arm(q):
        seen=titles(store.search(q["query"], k=UNITS*8))
        extra=[t for t in titles(c.search(q["query"],UNITS),UNITS*2) if t not in seen]
        return (extra+seen)[:UNITS] if extra else seen
    return arm
rng=random.Random(20260806); all_t=sorted({p["title"] for p in pool})
gold=lambda q:{v["title"] for v in q["evidence_list"] if v.get("title")}
arms={"our BM25": lambda q: titles(store.search(q["query"], k=UNITS*8)),
      "our graph (free vocabulary)": mk(Corpus(store,g_free,k=UNITS,hops=1,communities=False)),
      "our TYPED graph": mk(Corpus(store,g_typed,k=UNITS,hops=1,communities=False)),
      "typed + bridge filter": mk(Corpus(store,g_typed,k=UNITS,hops=1,
                                                 relations=BRIDGES,communities=False)),
      "· control: oracle": lambda q: list(gold(q))[:UNITS],
      "· control: noise": lambda q: rng.sample(all_t,UNITS)}
print(f"A2.5 · MultiHop-RAG · {len(qs)} questions · {UNITS} articles per answer\n")
print(f"  {'arm':<32}{'recall':>9}{'fully':>9}{'≥1':>7}{'vs BM25':>10}{'p':>9}")
base=None; rows={}
for name,arm in arms.items():
    per={i: recall(arm(q), gold(q)) for i,q in enumerate(qs)}
    if base is None: base=per
    p=paired({i:base[i]>=1.0 for i in base},{i:per[i]>=1.0 for i in per},quiet=True)
    rows[name]=(statistics.mean(per.values()),
                sum(v>=1.0 for v in per.values())/len(per),
                sum(v>0 for v in per.values())/len(per), p["only_B"],p["only_A"],p["p"])
    r,f,s,wb,wa,pp=rows[name]
    print(f"  {name:<32}{r:>9.3f}{f:>9.3f}{s:>7.3f}{wb:>6}–{wa:<4}{pp:>8.4f}", flush=True)
    json.dump({k:list(v) for k,v in rows.items()}, open("eval/results/a25_rows.json","w"))

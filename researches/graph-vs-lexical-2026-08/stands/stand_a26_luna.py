"""Hypothesis 2, stage 2 — the same corpus read by a stronger model."""
import sys, json, random, statistics, tempfile; sys.path.insert(0,"."); sys.path.insert(0,"eval")
from collections import Counter
from pathlib import Path
from bench import paired
from mhrag import load_corpus, load_queries
from stand_a1 import recall
from yait_byheart import Corpus, Graph, Knowledge
UNITS=10
pool=load_corpus(); title_of={f"p{i}":p["title"] for i,p in enumerate(pool)}
tmp=Path(tempfile.mkdtemp()); store=Knowledge(tmp/"m.db")
store.add([{"text":p["text"],"source":f"p{i}"} for i,p in enumerate(pool)])
def build(edges_path, graph_path):
    p=Path(graph_path)
    if not p.exists() or not p.stat().st_size:
        p.write_text(""); g=Graph(p)
        g.add([e for r in (json.loads(l) for l in open(edges_path)) for e in r["edges"]])
        return g
    return Graph(p)
g_free =build("eval/data/mhrag_edges.jsonl",       "eval/data/mhrag.graph.jsonl")
g_typed=build("eval/data/mhrag_edges_typed.jsonl", "eval/data/mhrag_typed.graph.jsonl")
g_luna =build("eval/data/mhrag_edges_luna.jsonl",  "eval/data/mhrag_luna.graph.jsonl")
for name,g in (("gpt-oss free",g_free),("gpt-oss typed",g_typed),("luna free",g_luna)):
    ents=Counter()
    for e in g: ents[e["s"]]+=1; ents[e["o"]]+=1
    br=sum(1 for v in ents.values() if v>1)
    print(f"  {name:<16}{len(g):>7} edges {len(ents):>7} nodes  bridges {br/len(ents):>5.1%}"
          f"  rels {len(Counter(e['p'] for e in g)):>6}", flush=True)
qs=[q for q in load_queries()["inference_query"]
    if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
def titles(rows,n=UNITS):
    out=[]
    for r in rows:
        t=title_of.get(r["source"] if isinstance(r,dict) else r)
        if t and t not in out: out.append(t)
        if len(out)>=n: break
    return out
def mk(g):
    c=Corpus(store,g,k=UNITS,hops=1,communities=False)
    def arm(q):
        seen=titles(store.search(q["query"], k=UNITS*8))
        extra=[t for t in titles(c.search(q["query"],UNITS),UNITS*2) if t not in seen]
        return (extra+seen)[:UNITS] if extra else seen
    return arm
rng=random.Random(20260806); all_t=sorted({p["title"] for p in pool})
gold=lambda q:{v["title"] for v in q["evidence_list"] if v.get("title")}
arms={"our BM25": lambda q: titles(store.search(q["query"], k=UNITS*8)),
      "graph · gpt-oss free": mk(g_free),
      "graph · gpt-oss typed": mk(g_typed),
      "graph · gpt-5.6-luna": mk(g_luna),
      "· control: oracle": lambda q: list(gold(q))[:UNITS],
      "· control: noise": lambda q: rng.sample(all_t,UNITS)}
print(f"\nStage 2 · MultiHop-RAG · {len(qs)} questions · {UNITS} articles per answer\n")
print(f"  {'arm':<24}{'recall':>9}{'fully':>9}{'>=1':>7}{'vs BM25':>10}{'p':>9}")
base=None; rows={}
for name,arm in arms.items():
    per={i: recall(arm(q), gold(q)) for i,q in enumerate(qs)}
    if base is None: base=per
    p=paired({i:base[i]>=1.0 for i in base},{i:per[i]>=1.0 for i in per},quiet=True)
    rows[name]=(statistics.mean(per.values()), sum(v>=1.0 for v in per.values())/len(per),
                sum(v>0 for v in per.values())/len(per), p["only_B"],p["only_A"],p["p"])
    r,f,s,wb,wa,pp=rows[name]
    print(f"  {name:<24}{r:>9.3f}{f:>9.3f}{s:>7.3f}{wb:>6}-{wa:<4}{pp:>8.4f}", flush=True)
json.dump({k:list(v) for k,v in rows.items()}, open("eval/results/a26_luna.json","w"), indent=1)

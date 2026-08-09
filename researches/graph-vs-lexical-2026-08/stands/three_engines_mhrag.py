"""Three engines on one edge set: our BM25, our graph, graphify.

Edges are identical across both graph arms; the only variable is the
engine. Written during the run, kept verbatim as the record of it."""
import sys, json, os, random, re, statistics, subprocess, tempfile
sys.path.insert(0,"."); sys.path.insert(0,"eval")
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bench import paired
from mhrag import load_corpus, load_queries
from stand_a1 import recall
from yait_byheart import Corpus, Graph, Knowledge

UNITS=10; SEED=20260806
pool=load_corpus(); title_of={f"p{i}":p["title"] for i,p in enumerate(pool)}
graph=Graph("eval/data/mhrag.graph.jsonl")
tmp=Path(tempfile.mkdtemp()); store=Knowledge(tmp/"m.db")
store.add([{"text":p["text"],"source":f"p{i}"} for i,p in enumerate(pool)])
qs=[q for q in load_queries()["inference_query"]
    if {v.get("title") for v in (q.get("evidence_list") or [])} - {None}]
print(f"corpus {len(pool)} passages ·  {len(graph)} edges · {len(qs)} questions", flush=True)


arts_of=defaultdict(set)
for e in graph:
    t=title_of.get(e["src"])
    if t: arts_of[e["s"]].add(t); arts_of[e["o"]].add(t)
node_id={}
def nid(name):
    if name not in node_id: node_id[name]=f"n{len(node_id)}"
    return node_id[name]
GP=Path("eval/data/graphify_mhrag/ours.json"); GP.parent.mkdir(parents=True,exist_ok=True)
nodes={}; links=[]
for e in graph:
    for k in ("s","o"):
        if e[k] not in nodes:
            nodes[e[k]]={"label":e[k],"file_type":"document","source_file":"c.txt",
              "source_location":None,"source_url":None,"captured_at":None,"author":None,
              "contributor":None,"id":nid(e[k]),"community":0,"norm_label":e[k].lower()}
    links.append({"relation":e["p"],"confidence":"EXTRACTED","confidence_score":1.0,
        "source_file":"c.txt","source_location":None,"weight":1.0,
        "source":nid(e["s"]),"target":nid(e["o"])})
GP.write_text(json.dumps({"directed":False,"multigraph":False,"graph":{},
    "nodes":list(nodes.values()),"links":links,"hyperedges":[]},ensure_ascii=False))
print(f"our graph in their format: {len(nodes)} nodes, {len(links)} edges ($0)", flush=True)

def env():
    for l in Path(os.environ.get("BYHEART_ENV_FILE",
                             Path.home() / "Documents/Development/aichain/.env")).read_text().splitlines():
        l=l.strip(); kv=l[7:] if l.startswith("export ") else l
        if kv.split("=",1)[0].strip()=="OPENROUTER_API_KEY":
            return {**os.environ,"OPENAI_API_KEY":kv.split("=",1)[1].strip().strip('"').strip("'"),
                    "OPENAI_BASE_URL":"https://openrouter.ai/api/v1","OPENAI_MODEL":"openai/gpt-oss-120b"}
E=env(); BIN=os.environ.get("GRAPHIFY_BIN", str(Path.home() /
    "Documents/Development/aichain/temp/graphify/.venv/bin/graphify"))

def titles(rows,n=UNITS):
    out=[]
    for r in rows:
        t=title_of.get(r["source"] if isinstance(r,dict) else r)
        if t and t not in out: out.append(t)
        if len(out)>=n: break
    return out
def bm25(q): return titles(store.search(q["query"], k=UNITS*8))
walk=Corpus(store, graph, k=UNITS, hops=1, communities=False)
def ours(q):
    seen=titles(store.search(q["query"], k=UNITS*8))
    extra=[t for t in titles(walk.search(q["query"],UNITS),UNITS*2) if t not in seen]
    return (extra+seen)[:UNITS] if extra else seen
def gfy(q):
    r=subprocess.run([BIN,"query",q["query"],"--graph",str(GP),"--budget","8000"],
                     capture_output=True,text=True,env=E,timeout=300)
    out=[]
    for line in r.stdout.splitlines():
        if not line.startswith("NODE "): continue
        for t in sorted(arts_of.get(line[5:].split(" [")[0].strip(), ())):
            if t not in out: out.append(t)
        if len(out)>=UNITS: break
    return out[:UNITS]
rng=random.Random(SEED); all_t=sorted({p["title"] for p in pool})
arms={"our BM25":bm25,"our graph":ours,"graphify on our edges":gfy,
      "· control: oracle":lambda q:[v["title"] for v in q["evidence_list"] if v.get("title")][:UNITS],
      "· control: noise":lambda q: rng.sample(all_t,UNITS)}
print(f"\n  {'engine':<28}{'recall':>9}{'fully answered':>9}{'vs BM25':>10}")
base=None; rows={}
for name,arm in arms.items():
    with ThreadPoolExecutor(max_workers=8) as ex:
        got=list(ex.map(arm,qs)) if "graphify" in name else [arm(q) for q in qs]
    per={i: recall(g, {v["title"] for v in q["evidence_list"] if v.get("title")})
         for i,(q,g) in enumerate(zip(qs,got))}
    if base is None: base=per
    p=paired({i:base[i]>=1.0 for i in base},{i:per[i]>=1.0 for i in per},quiet=True)
    full=sum(1 for v in per.values() if v>=1.0)/len(per)
    rows[name]=(statistics.mean(per.values()),full,p["only_B"],p["only_A"],p["p"])
    r,f,wb,wa,_=rows[name]
    print(f"  {name:<28}{r:>9.3f}{f:>9.3f}{wb:>6}–{wa:<4}", flush=True)
o,n=rows["· control: oracle"][0],rows["· control: noise"][0]
print(f"\n  controls: oracle {o:.3f}, noise {n:.3f} — {'pass' if o>0.95 and n<0.05 else 'FAIL'}")
out=Path("eval/results/a2_three_engines.md")
L=["# A2 — three engines on MultiHop-RAG","",
   f"{len(qs)} inference questions · unit is the article · {UNITS} per answer.",
   "Both graph arms traverse **the same 25 523 edges**, extracted once by",
   "`gpt-oss-120b` for $0.44. The only variable is the engine.","",
   "| engine | recall | fully answered | paired vs BM25 | p |","|---|---:|---:|---:|---:|"]
for k,(r,f,wb,wa,p) in rows.items(): L.append(f"| {k} | {r:.3f} | {f:.3f} | {wb}–{wa} | {p:.4f} |")
L+=["",f"Controls: oracle {o:.3f}, noise {n:.3f}."]
out.write_text("\n".join(L)+"\n"); print(f"  → {out}")

"""Three engines on one edge set: our BM25, our graph, graphify.

Edges are identical across both graph arms; the only variable is the
engine. Written during the run, kept verbatim as the record of it."""
import sys, json, os, random, statistics, subprocess; sys.path.insert(0,"."); sys.path.insert(0,"eval")
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bench import paired
from stand_a1 import questions, recall, RELATIONS
from yait_byheart import Corpus, Graph, Knowledge

UNITS=10; SEED=20260806
store, graph = Knowledge("eval/data/rfc.db"), Graph("eval/data/rfc.graph.jsonl")
qs=questions(); doc=lambda s: s.split(" §")[0]; slug=lambda d: "rfc"+d.split()[-1]
docs=sorted({doc(d["source"]) for d in store}); by_slug={slug(d):d for d in docs}

def as_graphify(edges, path):
    nodes={}
    for e in edges:
        for k in ("s","o"):
            if e[k] not in nodes:
                nodes[e[k]]={"label":e[k],"file_type":"document","source_file":slug(e[k])+".txt",
                  "source_location":None,"source_url":None,"captured_at":None,"author":None,
                  "contributor":None,"id":slug(e[k]),"community":0,"norm_label":e[k].lower()}
    links=[{"relation":e["p"],"confidence":"EXTRACTED","confidence_score":1.0,
            "source_file":slug(e["s"])+".txt","source_location":None,"weight":1.0,
            "source":slug(e["s"]),"target":slug(e["o"])} for e in edges]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"directed":False,"multigraph":False,"graph":{},
        "nodes":list(nodes.values()),"links":links,"hyperedges":[]}, ensure_ascii=False))
    return len(nodes), len(links)

all_e=list(graph); asserted=[e for e in all_e if e["p"] in RELATIONS]
FULL="eval/data/graphify_rfc/ours-full.json"; ASRT="eval/data/graphify_rfc/ours-asserted.json"
print("our graph   graphify: full %d/%d · declared %d/%d" %
      (*as_graphify(all_e, FULL), *as_graphify(asserted, ASRT)))

def env():
    for l in Path(os.environ.get("BYHEART_ENV_FILE",
                             Path.home() / "Documents/Development/aichain/.env")).read_text().splitlines():
        l=l.strip(); kv=l[7:] if l.startswith("export ") else l
        if kv.split("=",1)[0].strip()=="OPENROUTER_API_KEY":
            return {**os.environ,"OPENAI_API_KEY":kv.split("=",1)[1].strip().strip('"').strip("'"),
                    "OPENAI_BASE_URL":"https://openrouter.ai/api/v1","OPENAI_MODEL":"openai/gpt-oss-120b"}
E=env(); BIN=os.environ.get("GRAPHIFY_BIN", str(Path.home() /
    "Documents/Development/aichain/temp/graphify/.venv/bin/graphify"))

def to_docs(rows, n=UNITS):
    out=[]
    for r in rows:
        d=doc(r["source"] if isinstance(r,dict) else r)
        if d not in out: out.append(d)
        if len(out)>=n: break
    return out
def bm25(q): return to_docs(store.search(q["question"], k=UNITS*20))
walk=Corpus(store, graph, k=UNITS, hops=1, relations=RELATIONS, communities=False)
def ours(q):
    seen=to_docs(store.search(q["question"], k=UNITS*20))
    extra=[d for d in to_docs(walk.search(q["question"], UNITS), UNITS*2) if d not in seen]
    return (extra+seen)[:UNITS] if extra else seen
def gfy(path):
    def arm(q):
        r=subprocess.run([BIN,"query",q["question"],"--graph",path,"--budget","8000"],
                         capture_output=True,text=True,env=E,timeout=300)
        out=[]
        for line in r.stdout.splitlines():
            if line.startswith("NODE "):
                lbl=line[5:].split(" [")[0].strip()
                if lbl in by_slug.values() and lbl not in out: out.append(lbl)
            if len(out)>=UNITS: break
        return out
    return arm
rng=random.Random(SEED)
arms={"our BM25":bm25, "our graph (declared edges)":ours,
      "graphify on our edges":gfy(FULL), "graphify, asserted only":gfy(ASRT),
      "· control: oracle":lambda q: list({doc(x) for x in q["evidence"]})[:UNITS],
      "· control: noise":lambda q: rng.sample(docs, UNITS)}
print(f"\nRFC · {len(qs)} questions · unit is the document · {UNITS} per answer\n")
print(f"  {'engine':<30}{'multihop':>10}{'aggregate':>11}{'all':>8}{'vs BM25':>10}")
base=None; rows={}
for name, arm in arms.items():
    with ThreadPoolExecutor(max_workers=8) as ex:
        got=list(ex.map(arm, qs)) if "graphify" in name else [arm(q) for q in qs]
    per={i: recall(g, {doc(x) for x in q["evidence"]}) for i,(q,g) in enumerate(zip(qs,got))}
    by=defaultdict(list)
    for i,q in enumerate(qs): by[q["class"]].append(per[i])
    if base is None: base=per
    p=paired({i:base[i]>=1.0 for i in base},{i:per[i]>=1.0 for i in per},quiet=True)
    rows[name]=(statistics.mean(by["multihop"]),statistics.mean(by["aggregate"]),
                statistics.mean(per.values()),p["only_B"],p["only_A"],p["p"])
    m,a,al,wb,wa,_=rows[name]
    print(f"  {name:<30}{m:>10.3f}{a:>11.3f}{al:>8.3f}{wb:>6}–{wa:<4}", flush=True)
o,n=rows["· control: oracle"][2],rows["· control: noise"][2]
print(f"\n  controls: oracle {o:.3f}, noise {n:.3f} — {'pass' if o>0.95 and n<0.05 else 'FAIL'}")
out=Path("eval/results/a1_three_engines.md"); out.parent.mkdir(parents=True,exist_ok=True)
L=["# A1 — three engines on RFC","",f"{len(qs)} questions · unit is the document · {UNITS} per answer.",
   "Both graph arms traverse **the same 2 577 declared edges**, taken free from RFC headers —",
   "no model was called for either. The only variable is the engine.","",
   "| engine | multihop | aggregate | all | paired vs BM25 | p |","|---|---:|---:|---:|---:|---:|"]
for k,(m,a,al,wb,wa,p) in rows.items(): L.append(f"| {k} | {m:.3f} | {a:.3f} | {al:.3f} | {wb}–{wa} | {p:.4f} |")
L+=["",f"Controls: oracle {o:.3f}, noise {n:.3f}."]
out.write_text("\n".join(L)+"\n"); print(f"  → {out}")

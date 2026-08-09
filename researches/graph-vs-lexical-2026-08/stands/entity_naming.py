"""Of the questions BM25 leaves incomplete, how many fail on a name?

The one niche a graph must own is the entity written two ways: "SBF" in one
article and "Sam Bankman-Fried" in another, which no inverted index will ever
join. This counts it."""
import sys, json, re, statistics; sys.path.insert(0,"."); sys.path.insert(0,"eval")
from collections import defaultdict
from mhrag import load_corpus, load_queries
UNITS=10
pool=load_corpus(); title_of={f"p{i}":p["title"] for i,p in enumerate(pool)}
rows=[json.loads(l) for l in open("researches/graph-vs-lexical-2026-08/raw/a2_extractors_rows.jsonl")]
bm={r["q"]:r for r in rows if r["arm"]=="our BM25"}
ents=defaultdict(set)   
for r in (json.loads(l) for l in open("eval/data/mhrag_edges_luna.jsonl")):
    for e in r["edges"]:
        t=title_of.get(e["src"])
        if t: ents[t] |= {e["s"], e["o"]}
text_of=defaultdict(str)
for p in pool: text_of[p["title"]] += " " + p["text"].lower()

def norm(x): return " ".join(sorted(set(re.sub(r"[^a-z0-9 ]"," ",x.lower()).split())-{"the","a","of","inc"}))
missed=[i for i,r in bm.items() if r["recall"]<1.0]
both=same=diff=neither=0
for i in missed:
    gold=bm[i]["gold"]
    got=set(bm[i]["hit"]); lost=[g for g in gold if g not in got]
    if not got or not lost: continue
    both+=1
    
    shared_exact=any(ents[a] & ents[b] for a in got for b in lost)
    shared_norm=any({norm(x) for x in ents[a]} & {norm(y) for y in ents[b]} for a in got for b in lost)
    
    if shared_exact: same+=1
    elif shared_norm: diff+=1
    else: neither+=1
print(f",  BM25    : {len(missed)}  {len(bm)}")
print(f": {both}\n")
print(f"{same:>5}  {same/both:>6.1%}")
print(f"-     {diff:>5}  {diff/both:>6.1%}  ←")
print(f"{neither:>5}  {neither/both:>6.1%}")

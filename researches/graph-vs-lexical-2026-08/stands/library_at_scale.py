"""Does the shipped search path hold at a size the unit tests never reach?

Runs `Corpus.search` over the real 21 569-node graph with an index across all
6 330 passages, and checks three things the suite cannot: that the walk does
not degenerate, that the graph is given its own budget rather than the
leftovers, and that the returned set differs from plain lexical search at
all. If it does not differ, the graph is decorative whatever it costs."""
import sys, time, statistics, tempfile; sys.path.insert(0,"."); sys.path.insert(0,"eval")
from pathlib import Path
from mhrag import load_corpus, load_queries
from yait_byheart import Corpus, Graph, Knowledge

pool=load_corpus()
d=tempfile.mkdtemp()
t0=time.time()
store=Knowledge(Path(d)/"mh.db")
store.add([{"text":p["text"], "source":f"p{i}"} for i,p in enumerate(pool)])
print(f"Knowledge: {len(store)}   {time.time()-t0:.1f} c")

g=Graph("eval/data/mhrag.graph.jsonl")
print(f"Graph: {len(g)} , {len(g._nodes())}")
c=Corpus(store, g, k=10)
qs=[q["query"] for q in load_queries()["inference_query"][:30]]
t0=time.time(); sizes=[]; lex_only=0
for q in qs:
    got=c.search(q)
    sizes.append(len(got))
    if len(got)<=10: lex_only+=1
print(f"Corpus.search: {statistics.median(sizes):.0f}"
      f"( k*2=20), {time.time()-t0:.1f} c  {len(qs)}")
print(f",     : {lex_only}/{len(qs)}")
plain=Knowledge(Path(d)/"mh.db")
diff=sum(1 for q in qs if {x['source'] for x in c.search(q)} !=
         {x['source'] for x in plain.search(q, k=10)})
print(f",      : {diff}/{len(qs)}")

"""
A graph over the MultiHop-RAG corpus, extracted by a model.

This is the stand the graph should have been measured on all along. Every
graph result so far was taken on LoCoMo — a dialogue — while the graph in this
library backs `external=`, a knowledge corpus. Measuring it on conversations
was the wrong room, and the null it produced there cannot answer the question
it was run for.

MultiHop-RAG is the right room: 609 news articles, and 816 inference questions
whose evidence is annotated as **three distinct articles**. A question there
cannot be answered from one passage, which is exactly the case a graph claims.

    python eval/extract_mhrag.py --estimate
    python eval/extract_mhrag.py

One call per article, not per passage: 609 calls instead of 6 330, and the
model sees a whole article at once, which is what lets it state a relation that
spans two paragraphs. Passages are tagged with their ids inside the prompt and
the model returns the id it drew each fact from, so an edge points at the same
unit retrieval returns — and an id the article does not contain is dropped, not
trusted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from mhrag import load_corpus                                   # noqa: E402
from extract_locomo import _triples                             # noqa: E402

OUT = HERE / "data" / "mhrag_edges.jsonl"
MODEL = "openai/gpt-oss-120b"
URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """\
Below is one news article, split into passages, each tagged by its id.

Extract the facts it states as triples. Return JSON only: a list of objects
with keys "s", "p", "o", "src".

  s     the subject — a person, company, product, place or organisation
  p     a short relation in snake_case, e.g. works_at, acquired, launched,
        accused_of, invested_in, reported_on, succeeded_by, located_in
  o     the object — an entity, amount, event or condition
  src   the id of the passage the fact came from, exactly as tagged

Rules:
- one fact per triple, and only facts the article actually states;
- do not invent a passage id; use the one that states the fact;
- name entities in full ("Sam Bankman-Fried", not "he", not "the founder"),
  because the same entity will appear in other articles and must match;
- prefer facts connecting two named entities over facts about one;
- skip boilerplate, bylines, subscription notices and navigation text.

Article:
"""


def key() -> str:
    env = Path(os.environ.get("BYHEART_ENV_FILE",
                          Path.home() / "Documents/Development/aichain/.env"))
    for line in env.read_text().splitlines():
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "OPENROUTER_API_KEY":
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENROUTER_API_KEY")


def articles() -> list:
    """
    The corpus grouped back into articles, with each passage given its id.

    `load_corpus` is the same chunking the retrieval arms use, so a passage id
    here is the identical unit an arm returns. Ids are positional and the
    chunker is deterministic, so they are stable across runs without being
    stored anywhere.
    """
    pool = load_corpus()
    by: dict = {}
    for i, p in enumerate(pool):
        by.setdefault(p["title"], []).append((f"p{i}", p["text"]))
    return [{"title": t, "ids": {i for i, _ in ps},
             "text": "\n\n".join(f"[{i}] {tx}" for i, tx in ps)}
            for t, ps in by.items()]


def ask(text: str, api_key: str, budget: int = 8000) -> "tuple[list, dict]":
    """
    One article's triples, retrying with a larger budget when the reply ran out.

    Retrying on *empty* content is not enough here, and the smoke run proved
    it: one article of two came back `finish_reason=length`, truncated inside
    its first object, and the salvage had nothing complete to keep — the
    article was lost whole. News articles run roughly twice a dialogue
    session, so a budget tuned on LoCoMo silently drops the long half of this
    corpus.

    So the retry triggers on truncation as well, and a truncated reply is only
    accepted once the budget can no longer grow — a partial list beats none,
    but only after asking properly.
    """
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT + text}],
        "max_tokens": budget,
    }).encode()
    req = urllib.request.Request(
        URL, data=body, headers={"Authorization": f"Bearer {api_key}",
                                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        got = json.load(r)
    choice = got["choices"][0]
    content = (choice["message"].get("content") or "").strip()
    stop = choice.get("finish_reason")
    if (not content or stop == "length") and budget < 32000:
        return ask(text, api_key, budget * 2)
    if not content:
        raise RuntimeError(f"empty at budget {budget}")
    return _triples(content, stop), got.get("usage", {})


def main() -> None:
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    MODEL = args.model

    todo_all = articles()
    if args.limit:
        todo_all = todo_all[:args.limit]
    chars = sum(len(a["text"]) for a in todo_all)
    tin = chars / 4 + len(todo_all) * 300
    tout = len(todo_all) * 1200
    print(f"{len(todo_all)} articles · {chars/1e6:.2f}M characters")
    print(f"≈ {tin/1e6:.2f}M in, {tout/1e6:.2f}M out → "
          f"≈ ${tin/1e6*0.04 + tout/1e6*0.17:.2f} on {MODEL}")
    if args.estimate:
        return

    done = set()
    if OUT.exists():
        for line in OUT.open():
            try:
                done.add(json.loads(line)["title"])
            except Exception:
                pass
    todo = [a for a in todo_all if a["title"] not in done]
    print(f"{len(todo)} to extract, {len(done)} already on disk → {OUT}\n")

    api_key = key()
    kept = dropped = 0
    t0 = time.time()
    lock = threading.Lock()
    counter = {"n": 0}

    def one(art):
        nonlocal kept, dropped
        try:
            triples, usage = ask(art["text"], api_key)
        except Exception as exc:
            print(f"  ! {art['title'][:40]}: {type(exc).__name__}: {exc}"[:120])
            return
        rows = []
        for t in triples:
            if not isinstance(t, dict):
                continue
            src = str(t.get("src") or "")
            # A passage id this article does not contain is an invented
            # locator, and an invented locator points the reader at text that
            # does not say what the edge claims.
            if src not in art["ids"]:
                dropped += 1
                continue
            if not all(str(t.get(k) or "").strip() for k in ("s", "p", "o")):
                dropped += 1
                continue
            rows.append({"s": str(t["s"]).strip(), "p": str(t["p"]).strip(),
                         "o": str(t["o"]).strip(), "src": src,
                         "title": art["title"]})
        with lock:
            kept += len(rows)
            counter["n"] += 1
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"title": art["title"], "edges": rows,
                                     "usage": usage}, ensure_ascii=False) + "\n")
            if counter["n"] % 50 == 0 or counter["n"] == len(todo):
                print(f"  {counter['n']}/{len(todo)}  kept {kept}  "
                      f"dropped {dropped}  {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    print(f"\ndone. {kept} edges kept, {dropped} dropped as unattributable")


if __name__ == "__main__":
    main()

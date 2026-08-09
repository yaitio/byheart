"""
Document summaries, written by a model that has not seen the questions.

This is the one paid step in the whole study, and what it buys is not compute.
The questions in `rfc_questions.py` were written by hand, by me, and I cannot
un-know what they ask; a descriptor I wrote would be contaminated in a way that
looks, in the numbers, exactly like a descriptor that works. So the summariser
is an outside model with the passages and nothing else.

    python eval/summarise.py            # build, resumable
    python eval/summarise.py --estimate # what it would cost first

Summaries are written to disk as they are produced, one JSON line each, so an
interrupted run resumes and costs nothing to continue. Every prompt is
identical apart from the document, and the prompt is in this file rather than
in a config, so it can be argued with.

What they are for: a **middle routing layer**. The coarse level (a graph
community) can hold twenty-eight documents and several thousand passages, and
ranking a broad question against all of them buries the sections that answer
it. A summary per document lets the question choose documents first. What
comes back is still source passages — a summary is never an answer here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from yait_byheart import Knowledge, Graph          # noqa: E402

STORE = HERE / "data" / "rfc.db"
GRAPH = HERE / "data" / "rfc.graph.jsonl"
OUT = HERE / "data" / "rfc_summaries.jsonl"

MODEL = "openai/gpt-oss-120b"
URL = "https://openrouter.ai/api/v1/chat/completions"
CAP = 40_000          # characters of a document fed to the model
WORDS = 160

PROMPT = (
    "Below are passages from one technical specification. Write a factual "
    f"summary of about {WORDS} words covering what the document specifies: "
    "its subject, the mechanisms it defines, and the specific things it "
    "requires or forbids. Name concrete terms — header fields, message types, "
    "parameters, limits — rather than describing them in general. Do not "
    "mention that you are summarising, and do not add commentary.\n\n"
)


def key() -> str:
    for line in open(Path(os.environ.get("BYHEART_ENV_FILE",
                        Path.home() / "Documents/Development/aichain/.env"))):
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "OPENROUTER_API_KEY":
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENROUTER_API_KEY")


def documents() -> "dict[str, list[str]]":
    """Passages grouped by the document they came from, communities only."""
    store, graph = Knowledge(STORE), Graph(GRAPH)
    inside = set()
    for group in graph.communities(relations=("obsoletes", "updates")):
        inside |= group
    out: "dict[str, list[str]]" = {}
    for d in store:
        doc = str(d.get("source", "")).split(" §")[0]
        if doc in inside:
            out.setdefault(doc, []).append(d["text"])
    return dict(sorted(out.items()))


def ask(text: str, api_key: str) -> "tuple[str, dict]":
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT + text[:CAP]}],
        # gpt-oss reasons before it answers and the reasoning is billed and
        # counted here: 400 was consumed entirely by it on 26 of 179
        # documents, leaving finish_reason "length" and a null content. The
        # budget has to cover the thinking as well as the summary.
        "max_tokens": 1400,
    }).encode()
    req = urllib.request.Request(
        URL, data=body,
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        got = json.load(r)
    message = got["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    if not content:
        raise RuntimeError(
            f"empty content, finish_reason="
            f"{got['choices'][0].get('finish_reason')}, "
            f"reasoning_tokens="
            f"{got.get('usage', {}).get('completion_tokens_details', {}).get('reasoning_tokens')}")
    return content, got.get("usage", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    docs = documents()
    if args.limit:
        docs = dict(list(docs.items())[:args.limit])

    chars = sum(min(CAP, sum(len(p) for p in ps)) for ps in docs.values())
    tokens_in = chars / 4
    tokens_out = len(docs) * WORDS * 1.4
    # OpenRouter list price for gpt-oss-120b, 2026-08: $0.04 / $0.17 per M
    cost = tokens_in / 1e6 * 0.04 + tokens_out / 1e6 * 0.17
    print(f"{len(docs)} documents · {chars/1e6:.1f} M characters fed "
          f"(capped at {CAP:,} each)")
    print(f"≈ {tokens_in/1e6:.2f} M in, {tokens_out/1e6:.2f} M out "
          f"→ ≈ ${cost:.3f} on {MODEL}")
    if args.estimate:
        return

    done = set()
    if OUT.exists():
        for line in OUT.open():
            try:
                done.add(json.loads(line)["doc"])
            except Exception:
                pass
    todo = [d for d in docs if d not in done]
    print(f"{len(todo)} to write, {len(done)} already on disk → {OUT}\n")

    api_key = key()
    spent_in = spent_out = 0
    t0 = time.time()
    for i, doc in enumerate(todo, 1):
        text = "\n\n".join(docs[doc])
        try:
            summary, usage = ask(text, api_key)
        except Exception as exc:
            print(f"  ! {doc}: {type(exc).__name__}: {exc}")
            continue
        spent_in += usage.get("prompt_tokens", 0)
        spent_out += usage.get("completion_tokens", 0)
        # Straight to disk, before the next one starts.
        with OUT.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"doc": doc, "summary": summary,
                                 "model": MODEL,
                                 "usage": usage}, ensure_ascii=False) + "\n")
        if i % 20 == 0 or i == len(todo):
            spent = spent_in / 1e6 * 0.04 + spent_out / 1e6 * 0.17
            print(f"  {i}/{len(todo)}  ${spent:.3f}  {time.time()-t0:.0f}s")

    print(f"\ndone. {sum(1 for _ in OUT.open())} summaries on disk")


if __name__ == "__main__":
    main()

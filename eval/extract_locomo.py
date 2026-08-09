"""
A graph over LOCOMO conversations, extracted by a model.

Every graph in this study so far came free: the RFC series declares its own
relations in document headers, so the edges were exact by construction and cost
nothing. That is a property of that corpus, not of graphs, and it left the
study's largest question open — does any of this survive when the edges have to
be *extracted*, with a model, from prose that declares nothing?

LOCOMO answers it. Ten multi-session conversations, no declared structure, and
an annotation set that says which turns support each answer. So extraction
quality is checkable twice over: the turn a triple claims to come from either
exists or does not, and the retrieval it enables either finds the annotated
evidence or does not.

    python eval/extract_locomo.py --estimate
    python eval/extract_locomo.py

One call per session, resumable, written to disk as it goes. The locator on
every edge is a turn id (`D1:3`) — the same identifier LOCOMO uses for
evidence, so an extracted edge points at exactly the unit the benchmark grades
against.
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

LOCOMO = HERE / "data" / "locomo10.json"
OUT = HERE / "data" / "locomo_edges.jsonl"

MODEL = "openai/gpt-oss-120b"   # overridable: --model
URL = "https://openrouter.ai/api/v1/chat/completions"

PROMPT = """\
Below is one session of a conversation, with each line tagged by its turn id.

Extract the facts stated about the speakers as triples. Return JSON only: a
list of objects with keys "s", "p", "o", "turn".

  s     the subject, normally a speaker's name
  p     a short relation in snake_case, e.g. works_as, lives_in, enjoys,
        struggles_with, plans_to, owns, visited, health_issue
  o     the object — a thing, place, activity, condition or person
  turn  the id of the single line the fact came from, exactly as tagged

Rules:
- one fact per triple, and only facts actually stated in this session;
- do not invent a turn id; if a fact spans two lines, use the one that states it;
- prefer the speaker's name over a pronoun as the subject;
- skip pleasantries, greetings and anything that states nothing about a person.

Session:
"""


def key() -> str:
    for line in open(Path(os.environ.get("BYHEART_ENV_FILE",
                        Path.home() / "Documents/Development/aichain/.env"))):
        line = line.strip()
        kv = line[7:] if line.startswith("export ") else line
        if kv.split("=", 1)[0].strip() == "OPENROUTER_API_KEY":
            return kv.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no OPENROUTER_API_KEY")


def sessions() -> list:
    """Every session of every conversation, with its turns and ids."""
    out = []
    for ci, conv in enumerate(json.loads(LOCOMO.read_text())):
        c = conv["conversation"]
        for name in sorted((k for k in c if k.startswith("session_")
                            and not k.endswith("date_time")),
                           key=lambda k: int(k.split("_")[1])):
            turns = c[name]
            if not turns:
                continue
            out.append({
                "conv": ci, "session": name,
                "when": c.get(f"{name}_date_time", ""),
                "ids": {t.get("dia_id") for t in turns},
                "text": "\n".join(f'[{t.get("dia_id")}] {t.get("speaker")}: '
                                  f'{t.get("text", "")}' for t in turns),
            })
    return out


def ask(text: str, api_key: str, budget: int = 4000) -> "tuple[list, dict]":
    """
    One session's triples, retrying once with a larger budget.

    The budget has to cover the *thinking* as well as the answer, and how much
    thinking there is depends on the model, not on the task: gpt-oss-120b
    needed 4 000 and a reasoning model needed far more. Measured — kimi-k2.6
    returned `finish_reason=length` with empty content on 38 of 54 sessions at
    4 000, having spent all of it before writing a character. Doubling once is
    cheaper than guessing high for every model.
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
    content = (got["choices"][0]["message"].get("content") or "").strip()
    if not content:
        if budget < 32000:
            return ask(text, api_key, budget * 4)
        raise RuntimeError(
            f"empty content at budget {budget}, finish_reason="
            f"{got['choices'][0].get('finish_reason')}")
    return _triples(content, got["choices"][0].get("finish_reason")), \
        got.get("usage", {})


_OBJECT = re.compile(r"\{[^{}]*\}")


def _triples(content: str, finish_reason: str = "") -> list:
    """
    Whatever triples the reply contains, including from a truncated one.

    The model reasons before it answers, so a long session can spend the
    budget mid-list and return `[{...},{...},{"s":"Sam","p":"needs` — a list
    that never closes. Insisting on a closing bracket threw away every triple
    already written: 43 of 244 sessions were lost that way, whole, not one
    edge at a time.

    The objects here are flat — s, p, o, turn, no nesting — so each complete
    `{...}` can be read on its own and a half-written last one simply is not
    one. A truncated reply is a partial result, not a failure.
    """
    block = re.search(r"\[.*\]", content, re.DOTALL)
    if block:
        try:
            return json.loads(block.group(0))
        except json.JSONDecodeError:
            pass
    out = []
    for m in _OBJECT.finditer(content):
        try:
            row = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "turn" in row:
            out.append(row)
    if not out:
        raise RuntimeError(
            f"no usable triples (finish_reason={finish_reason}): "
            f"{content[:100]!r}")
    return out


def main() -> None:
    global MODEL, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    # A stronger extractor on a couple of conversations answers the one
    # question a negative result cannot answer on its own: was the idea wrong,
    # or the extractor too cheap?
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--convs", default="", help="comma-separated indices")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    MODEL = args.model
    if args.out:
        OUT = HERE / "data" / args.out
    todo_all = sessions()
    if args.convs:
        keep = {int(c) for c in args.convs.split(",")}
        todo_all = [s for s in todo_all if s["conv"] in keep]
    if args.limit:
        todo_all = todo_all[:args.limit]
    chars = sum(len(s["text"]) for s in todo_all)
    tokens_in = chars / 4 + len(todo_all) * 250
    tokens_out = len(todo_all) * 900
    print(f"{len(todo_all)} sessions across "
          f"{len({s['conv'] for s in todo_all})} conversations · "
          f"{chars/1e6:.2f} M characters")
    print(f"≈ {tokens_in/1e6:.2f} M in, {tokens_out/1e6:.2f} M out → "
          f"≈ ${tokens_in/1e6*0.04 + tokens_out/1e6*0.17:.3f} on {MODEL}")
    if args.estimate:
        return

    done = set()
    if OUT.exists():
        for line in OUT.open():
            try:
                row = json.loads(line)
                done.add((row["conv"], row["session"]))
            except Exception:
                pass
    todo = [s for s in todo_all if (s["conv"], s["session"]) not in done]
    print(f"{len(todo)} to extract, {len(done)} already on disk → {OUT}\n")

    api_key = key()
    kept = dropped = 0
    t0 = time.time()
    lock = threading.Lock()
    counter = {"n": 0}

    def one(sess):
        nonlocal kept, dropped
        try:
            triples, usage = ask(sess["text"], api_key)
        except Exception as exc:
            print(f"  ! {sess['conv']}/{sess['session']}: "
                  f"{type(exc).__name__}: {exc}")
            return
        rows = []
        for t in triples:
            if not isinstance(t, dict):
                continue
            turn = str(t.get("turn") or "")
            # A turn id the session does not contain is an invented locator,
            # and an invented locator is worse than a missing edge: it points
            # the reader at text that does not say what the edge claims.
            if turn not in sess["ids"]:
                dropped += 1
                continue
            if not all(str(t.get(k) or "").strip() for k in ("s", "p", "o")):
                dropped += 1
                continue
            rows.append({"s": str(t["s"]).strip(), "p": str(t["p"]).strip(),
                         "o": str(t["o"]).strip(), "src": turn,
                         "conv": sess["conv"], "session": sess["session"],
                         "when": sess["when"]})
        # One writer at a time, and the line reaches disk before the next
        # session starts — a run interrupted at ninety per cent keeps ninety
        # per cent.
        with lock:
            kept += len(rows)
            counter["n"] += 1
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"conv": sess["conv"],
                                     "session": sess["session"],
                                     "edges": rows, "usage": usage},
                                    ensure_ascii=False) + "\n")
            if counter["n"] % 25 == 0 or counter["n"] == len(todo):
                print(f"  {counter['n']}/{len(todo)}  kept {kept}  "
                      f"dropped {dropped}  {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))

    print(f"\ndone. {kept} edges kept, {dropped} dropped as unattributable")


if __name__ == "__main__":
    main()

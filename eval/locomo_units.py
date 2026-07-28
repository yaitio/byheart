"""
Reproduction: is a topic segment a better retrieval unit than a turn or a
session? Measured on LoCoMo, the benchmark SeCom (ICLR 2025) reports on.

LoCoMo annotates every question with `evidence` — the dialogue ids that contain
the answer. That makes retrieval measurable **without a judge model**: did the
retrieved context include the evidence turns, under an equal token budget? It
isolates exactly the claim under test, since SeCom's thesis is about the unit of
retrieval and not about generation.

Five banks over identical text, identical retriever, identical budget:

    turn      one memory per utterance          (SeCom's Turn-Level)
    session   one memory per session            (SeCom's Session-Level)
    fixed     fixed-size chunks, ignoring turns (what most RAG does)
    segment   topically coherent runs from an LLM segmenter  (SeCom)
    oracle    perfect segments from the evidence itself — the ceiling any
              segmentation could reach, so a gain can be read as a fraction of
              what is achievable rather than as a bare number

Scoring is evidence recall at budget, plus how much of the budget was spent.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "locomo10.json"


def load(n_convs: int = 2) -> list:
    """Flatten LoCoMo conversations into ordered turns with their dia_id."""
    out = []
    for sample in json.load(DATA.open())[:n_convs]:
        conv = sample["conversation"]
        keys = sorted((k for k in conv
                       if k.startswith("session_") and not k.endswith("date_time")),
                      key=lambda k: int(k.split("_")[1]))
        turns = []
        for k in keys:
            date = conv.get(f"{k}_date_time", "")
            for t in conv[k]:
                turns.append({"id": t.get("dia_id", ""), "session": k, "date": date,
                              "speaker": t.get("speaker", ""),
                              "text": t.get("text", "") or ""})
        qa = [q for q in sample.get("qa", [])
              if q.get("evidence") and q.get("question")]
        out.append({"turns": turns, "qa": qa, "sample_id": sample.get("sample_id")})
    return out


# ── memory banks: same text, different unit ──────────────────────────────────

def _unit(turns, lo, hi, kind):
    body = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[lo:hi])
    return {"kind": kind, "lo": lo, "hi": hi, "turns": turns,
            "ids": {turns[i]["id"] for i in range(lo, hi)},
            "date": turns[lo]["date"],
            "text": f'[{turns[lo]["date"]}]\n{body}'}


def clip(unit, room):
    """
    Shrink a unit to fit, dropping whole turns from the end.

    Clipping the text alone would leave `ids` claiming turns whose words are no
    longer in the context, and evidence recall would be credited for material
    the reader never saw. The unit has to shrink honestly or not at all.
    """
    turns = unit["turns"]
    hi = unit["lo"]
    while hi < unit["hi"]:
        trial = _unit(turns, unit["lo"], hi + 1, unit["kind"])
        if len(trial["text"]) > room:
            break
        hi += 1
    if hi == unit["lo"]:
        return None
    return _unit(turns, unit["lo"], hi, unit["kind"])


def bank_turn(turns):
    return [_unit(turns, i, i + 1, "turn") for i in range(len(turns))]


def bank_session(turns):
    out, start = [], 0
    for i in range(1, len(turns) + 1):
        if i == len(turns) or turns[i]["session"] != turns[start]["session"]:
            out.append(_unit(turns, start, i, "session"))
            start = i
    return out


def bank_fixed(turns, size=900):
    out, start, acc = [], 0, 0
    for i, t in enumerate(turns):
        acc += len(t["text"])
        if acc >= size:
            out.append(_unit(turns, start, i + 1, "fixed"))
            start, acc = i + 1, 0
    if start < len(turns):
        out.append(_unit(turns, start, len(turns), "fixed"))
    return out


def bank_segment(turns, boundaries):
    cuts = sorted(set([0] + [b for b in boundaries if 0 < b < len(turns)]))
    return [_unit(turns, a, b, "segment")
            for a, b in zip(cuts, cuts[1:] + [len(turns)]) if b > a]


def bank_oracle(turns, qa, pad=1):
    """
    Upper bound: a unit around each question's evidence.

    Not a system anyone could build — it reads the answers. It exists so the
    other numbers can be read against what perfect segmentation would give.
    """
    idx = {t["id"]: i for i, t in enumerate(turns)}
    spans = set()
    for q in qa:
        hits = sorted(idx[e] for e in q["evidence"] if e in idx)
        if hits:
            spans.add((max(0, hits[0] - pad), min(len(turns), hits[-1] + 1 + pad)))
    return [_unit(turns, a, b, "oracle") for a, b in sorted(spans)]


def bank_folded(turns, boundaries, qa_topics=None):
    """
    Units for the folded view: the same segments, but each also carries a card
    so it can be rendered at reduced resolution.

    The bank itself is identical to `segment` — folding is a property of how a
    view is *assembled*, not of how memory is *stored*. Keeping the two apart
    matters: it means the comparison isolates the assembly policy and does not
    quietly change the units underneath it.
    """
    units = bank_segment(turns, boundaries)
    for u in units:
        head = turns[u["lo"]]
        speakers = sorted({turns[i]["speaker"] for i in range(u["lo"], u["hi"])})
        u["card"] = (f'[{head["date"]}: {", ".join(speakers)}, '
                     f'{u["hi"] - u["lo"]} turns]')
        u["line"] = f'[{u["lo"]}-{u["hi"]}]'      # cheapest presence marker
        u["kind"] = "folded"
    return units



def retrieve(bank, ranker, query, budget_chars):
    """
    Fill the budget in rank order, and never exceed it.

    An earlier version admitted the top-ranked unit whatever its size, so a
    coarse bank quietly received several times the context of a fine one and
    "won" on recall. A budget that only some banks respect is not a budget.
    A unit larger than the whole budget is truncated, which is what any real
    system would do rather than skip the best match outright.
    """
    picked, used = [], 0
    for i in ranker.rank(query):
        if used >= budget_chars:
            break
        u = bank[i]
        room = budget_chars - used
        if len(u["text"]) > room:
            if not picked:                     # keep the best match, clipped
                c = clip(u, room)
                if c:
                    picked.append(c)
                    used += len(c["text"])
            break
        picked.append(u)
        used += len(u["text"])
    return picked, used


def evidence_recall(picked, evidence):
    got = set().union(*[p["ids"] for p in picked]) if picked else set()
    need = set(evidence)
    return len(need & got) / len(need) if need else 0.0


class BM25:
    K1, B = 1.5, 0.75

    def __init__(self, docs):
        self.docs = [_W.findall(d.lower()) for d in docs]
        self.n = len(self.docs) or 1
        self.avg = sum(len(d) for d in self.docs) / self.n
        self.tf = [{} for _ in self.docs]
        df = {}
        for i, d in enumerate(self.docs):
            for w in d:
                self.tf[i][w] = self.tf[i].get(w, 0) + 1
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for w, c in df.items()}

    def rank(self, query):
        q = _W.findall(query.lower())
        scores = []
        for i, d in enumerate(self.docs):
            dl, s = len(d), 0.0
            for w in q:
                f = self.tf[i].get(w, 0)
                if f:
                    s += self.idf.get(w, 0.0) * f * (self.K1 + 1) / (
                        f + self.K1 * (1 - self.B + self.B * dl / (self.avg or 1)))
            scores.append(s)
        return sorted(range(len(self.docs)), key=lambda i: -scores[i])


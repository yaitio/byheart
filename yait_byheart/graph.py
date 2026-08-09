"""
A graph over the corpus: what is connected to what, and where it was said.

This is the store and the reading, not the extraction. Pulling entities and
relations out of prose takes a model, and the package makes no model call —
that is the property that turns a corpus into a **file** you can copy rather
than a service someone has to keep running, and it is worth more than the
convenience of shipping an extractor. Feed it triples from wherever you like;
it will index them, walk them, and hand back the passages they point at.

    from yait_byheart import Graph, Knowledge

    g = Graph("books.edges.jsonl")
    g.add([{"s": "Oslo", "p": "capital_of", "o": "Norway",
            "src": "book:hobsbawm#p112", "q": "Oslo is the capital of Norway"}])

    g.neighbours("Oslo")            # {'Norway'}
    g.sources_for("Oslo")           # {'book:hobsbawm#p112'}

Two append-only logs and nothing else is truth. Everything a query touches —
adjacency, the token index, canonical identity — is rebuilt from them in one
pass and thrown away freely, the same split the conversation memory already
uses between its turns and its BM25 index.

**Entities are not resolved in the edge log.** Two hundred pages later "the
capital" turns out to be the node "Oslo", and if canonical ids were baked into
the edges that discovery would be a rewrite. A second log carries aliases, and
identity is a union-find over it at index time; a wrong merge is corrected by
appending a correction, never by editing history. The same discipline the
segment boundaries follow — settled ones do not move.

**Every edge carries where it came from and, if you supply it, the sentence it
came from.** The locator is what joins back to a ``Knowledge`` store, so an
answer can be a passage rather than a paraphrase; the quote is what makes an
edge someone else built checkable at all, which is the difference between a
graph you can distribute and one people have to take on faith.
"""

from __future__ import annotations

import json
from collections import defaultdict
from math import log as _log
from pathlib import Path
from typing import Any, Iterable, Iterator

from .memory import _W, _stem

__all__ = ["Graph"]

VERSION = 1


#: Editorial standing on a contested fact, which is **not** the same thing as
#: ``c``. ``c`` is how sure whoever extracted the edge was; ``rank`` is where a
#: curator stands when sources disagree. Folding them loses the distinction
#: exactly where a conflict matters most — measured on Wikidata, 1.3 % of
#: statements carry a non-default rank, and every one of them is a fact
#: somebody argued about.
RANKS = ("preferred", "normal", "deprecated")


def _norm(edge: Any) -> dict:
    if not isinstance(edge, dict):
        raise TypeError(f"an edge is a dict, got {type(edge).__name__}")
    for field in ("s", "p", "o"):
        if not str(edge.get(field) or "").strip():
            raise ValueError(f"an edge needs {field!r}: {edge!r}")
    out = {"s": str(edge["s"]).strip(), "p": str(edge["p"]).strip(),
           "o": str(edge["o"]).strip(), "src": str(edge.get("src") or ""),
           "q": str(edge.get("q") or ""), "c": float(edge.get("c", 1.0))}

    # Qualifiers: when a statement holds only within a period, at a place, in
    # a role. Added after importing real Wikidata, where **18.7 %** of 2 548
    # statements carried one — not an edge case. Strip them and "Bach worked
    # in Leipzig" loses the only thing that made it answerable. Kept as an
    # opaque map rather than modelled: their vocabulary belongs to whoever
    # produced the data, and inventing our own would guarantee a lossy
    # translation on the way in.
    qual = edge.get("qual")
    if qual:
        if not isinstance(qual, dict):
            raise TypeError("'qual' is a dict of qualifier name → value")
        out["qual"] = qual

    rank = edge.get("rank")
    if rank:
        if rank not in RANKS:
            raise ValueError(f"'rank' is one of {RANKS}, got {rank!r}")
        if rank != "normal":
            out["rank"] = rank

    extra = {k: v for k, v in edge.items()
             if k not in out and k not in ("seq", "qual", "rank")}
    if extra:
        out["x"] = extra
    return out


class Graph:
    """
    Edges and aliases on disk, indexes in memory.

    ``path`` names the edge log; the alias log sits beside it with
    ``.aliases`` in place of the final suffix, so a pack is a directory of
    files whose names say what they are and one of them can be left out —
    which is how a distributable pack drops its quotes to stay on the right
    side of copyright without becoming a different format.
    """

    def __init__(self, path: "str | Path") -> None:
        self.path = Path(path)
        self.alias_path = self.path.with_suffix(".aliases" + self.path.suffix)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._edges: "list[dict]" = []
        self._aliases: "list[dict]" = []
        self._dirty = True
        self._load()

    # ── on disk ──────────────────────────────────────────────────────────
    def _load(self) -> None:
        self._edges = list(_read(self.path))
        self._aliases = list(_read(self.alias_path))
        self._dirty = True

    def add(self, edges: "Iterable[Any]") -> int:
        """
        Append edges. Nothing is ever updated in place.

        ``seq`` is assigned here and never reused, so a later tombstone can
        refer to an edge that is no longer readable and every index built from
        the log agrees on what came before what.
        """
        rows, start = [], self._next_seq()
        for i, edge in enumerate(edges):
            row = _norm(edge)
            row["seq"] = start + i
            rows.append(row)
        _append(self.path, rows)
        self._edges.extend(rows)
        self._dirty = True
        return len(rows)

    def alias(self, alias: str, of: str, *, src: str = "", c: float = 1.0,
              retract: bool = False) -> None:
        """
        Record that two surface forms name one thing — or that they do not.

        Appending, not editing: a merge discovered late must not rewrite the
        edges that used the old form, or every index and every stored locator
        pointing at them silently changes meaning.

        ``retract=True`` appends a denial rather than deleting the claim. A
        union cannot be undone once made, so retractions are collected *before*
        any merging and the denied pair is simply never joined; the mistaken
        line stays in the log, which is the only way a reader can tell that the
        question was settled rather than never asked.

        Note that denying one pair does not always separate two names: if they
        are also joined through a third, they stay together, and correctly so —
        the relation is what it is, not what any single line says.
        """
        row = {"alias": str(alias).strip(), "of": str(of).strip(),
               "src": src, "c": float(c)}
        if not row["alias"] or not row["of"]:
            raise ValueError("an alias needs both names")
        if retract:
            row["retract"] = True
        _append(self.alias_path, [row])
        self._aliases.append(row)
        self._dirty = True

    def forget(self, src: str) -> int:
        """
        Retire every edge from one source, and erase its quotes for good.

        The edge stays as a tombstone because ``seq`` must not be reused, but
        the quote is overwritten on disk — the reason to forget a source is
        usually that its text should not be held, and a tombstone that keeps
        the sentence would defeat it. The counterpart of ``Memory.redact``.
        """
        n = 0
        for edge in self._edges:
            if edge.get("src") == src and not edge.get("dead"):
                edge["dead"] = True
                edge["q"] = ""
                n += 1
        if n:
            _rewrite(self.path, self._edges)
            self._dirty = True
        return n

    # ── identity ─────────────────────────────────────────────────────────
    def _build(self) -> None:
        """Union-find over the alias log, then every index in one pass."""
        parent: "dict[str, str]" = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                # The shorter surface form wins, so a canonical name is the
                # plainest one seen rather than whichever happened to arrive
                # first — "Oslo" over "the capital of Norway".
                keep, drop = sorted((ra, rb), key=lambda s: (len(s), s))
                parent[drop] = keep

        # Retractions first, and unordered — a denial written after the claim
        # it denies still has to reach it, and a union already made cannot be
        # undone by anything that runs later.
        denied = {frozenset((r["alias"], r["of"]))
                  for r in self._aliases if r.get("retract")}
        for row in self._aliases:
            if row.get("retract"):
                continue
            if frozenset((row["alias"], row["of"])) in denied:
                continue
            union(row["alias"], row["of"])

        self._canon = {}
        self._adj: "dict[str, set[str]]" = defaultdict(set)
        # Both directions. A relation like "obsoletes" only answers the
        # question people actually ask — *what replaced this* — when read
        # backwards, and an index holding one side silently returns nothing
        # rather than saying it cannot look that way.
        self._out: "dict[str, list[dict]]" = defaultdict(list)
        self._in: "dict[str, list[dict]]" = defaultdict(list)
        self._src: "dict[str, set[str]]" = defaultdict(set)
        self._tok: "dict[str, set[str]]" = defaultdict(set)

        for edge in self._edges:
            if edge.get("dead"):
                continue
            s, o = find(edge["s"]), find(edge["o"])
            self._canon[edge["s"]], self._canon[edge["o"]] = s, o
            self._adj[s].add(o)
            self._adj[o].add(s)
            self._out[s].append(edge)
            self._in[o].append(edge)
            if edge["src"]:
                self._src[s].add(edge["src"])
                self._src[o].add(edge["src"])
            for name in (edge["s"], edge["o"]):
                node = find(name)
                for word in _W.findall(name.lower()):
                    # The same stemmer the retriever uses. Two tokenizers
                    # would let the graph find entities the lexical index
                    # cannot then score, and nothing would say so.
                    self._tok[_stem(word)].add(node)
        self._find = find
        self._dirty = False

    def _index(self):
        if self._dirty:
            self._build()

    def canonical(self, name: str) -> str:
        self._index()
        return self._find(name)

    # ── reading ──────────────────────────────────────────────────────────
    def mentions(self, query: str, share: float = 0.1,
                 k: int = 32) -> "set[str]":
        """
        Nodes whose name shares a *distinguishing* word with the query.

        A word carried by more than ``share`` of the entities names nothing:
        every node in an RFC graph contains "RFC", so matching on it returns
        the whole corpus and the caller cannot tell a hit from a flood.

        **A share of the vocabulary is not a test of distinctiveness**, which
        a graph of three hundred rigid names hid for as long as that was the
        only graph measured. At 300 nodes the ceiling is 30 and the filter
        bites; at 21 441 it is 2 144, so a word matching two thousand names
        passes as "distinguishing" and empties them all into the result.
        Measured on an extracted news graph: 3 350 entities per question,
        reaching 99 % of the corpus at one hop — a walk that returns
        everything selects nothing, and the arm was plain lexical search
        wearing a costume. Lowering ``share`` by five hundred-fold did not
        help; the flood is in the shape of the rule, not its constant.

        So the ceiling stays as a first cut and the survivors are *ranked* —
        by the rarity of the word that matched them, which is the idf this
        docstring used to say it could not compute — and only the best ``k``
        are returned. Small graphs are untouched: where a query matches two
        names, ranking two names changes nothing.

        ``k`` is chosen on what the walk *reaches*, never on a score. Measured
        on a 21 441-node extracted graph over 606 documents, the median share
        of the corpus reachable at one hop runs 1 % · 6 % · **13 %** · 26 % ·
        61 % · 83 % for k = 4 · 16 · **32** · 64 · 128 · 512. Past sixty-odd
        the walk stops narrowing anything, and an arm that returns the corpus
        cannot be distinguished from lexical search — which is precisely how
        this defect stayed invisible. Thirty-two keeps a fourfold margin
        below that. On a 300-node graph the value never binds: one entity,
        thirteen nodes reached, identical at every k above.

        ``share`` is close to inert at its default and is kept for graphs
        whose shape differs, not as a knob to reach for. On the same 21 441
        node graph the result is byte-identical for every value from 0.1 to
        1.0 across fifty questions, and differs on all fifty below 0.02: at a
        tenth of the vocabulary almost no word is common enough to be cut, so
        the ranking decides everything. Tightening it excludes words from
        voting, which is a different instrument from limiting how many nodes
        win.

        Falls back to the unfiltered match when nothing distinguishing is
        left, so a query made entirely of common words still returns
        something rather than silently nothing.
        """
        self._index()
        total = max(1, len(self._nodes()))
        ceiling = max(1, int(total * share))
        scored: "dict[str, float]" = defaultdict(float)
        loose: "set[str]" = set()
        for word in _W.findall(query.lower()):
            hits = self._tok.get(_stem(word), set())
            if not hits:
                continue
            loose |= hits
            if len(hits) > ceiling:
                continue
            # A word matching one name in ten thousand identifies; one
            # matching a tenth of them merely co-occurs. Weight by how much
            # the match narrows the field, and let several weak matches on
            # the same name still add up to a strong one.
            weight = _log(total / len(hits))
            for node in hits:
                scored[node] += weight
        # The fallback is where the flood came back. Returning `loose` whole
        # meant a query of nothing but common words — "quarterly report" over
        # a corpus of quarterly reports — handed back every node it touched:
        # 3 000 of 3 000, measured. It is the same defect one branch to the
        # left, and it survived the first fix because the tests never asked a
        # question made only of common words.
        pool = scored or {n: 0.0 for n in loose}
        if not pool:
            return set()
        if len(pool) <= k:
            return set(pool)
        # Ties are broken by name so the result is stable run to run; a walk
        # that returns a different set each time cannot be compared with
        # itself, let alone with anything else.
        best = sorted(pool, key=lambda n: (-pool[n], n))
        return set(best[:k])

    def _nodes(self) -> "set[str]":
        self._index()
        return set(self._adj) | set(self._out) | set(self._in)

    def neighbours(self, entity: str, hops: int = 1) -> "set[str]":
        """
        Everything reachable within ``hops`` edges, excluding the start.

        One hop is the default because two already stops selecting. Measured
        on an extracted graph of 21 441 nodes over 606 documents, the median
        share of the corpus a walk reaches is **14 %** at one hop, **70 %** at
        two and 92 % at three; the RFC graph behaves the same way in
        miniature, 10 nodes then 190 then 270. Past the first hop the walk is
        no longer choosing where to look — it is handing back the corpus, and
        an arm built on it cannot be told apart from lexical search.
        """
        self._index()
        seen = {self._find(entity)}
        frontier = set(seen)
        for _ in range(max(0, hops)):
            nxt: "set[str]" = set()
            for node in frontier:
                nxt |= self._adj.get(node, set())
            frontier = nxt - seen
            seen |= frontier
        return seen - {self._find(entity)}

    def edges_of(self, entity: str, direction: str = "both") -> "list[dict]":
        """
        Edges touching an entity.

        ``direction`` is ``"out"`` (the entity is the subject), ``"in"`` (it is
        the object) or ``"both"``. The default is both because the useful
        question about a directed relation is usually the reverse one — *what
        replaced this*, not *what did this replace* — and a caller who forgets
        to ask that way gets an empty list rather than an error.
        """
        self._index()
        node = self._find(entity)
        if direction not in ("out", "in", "both"):
            raise ValueError("direction is 'out', 'in' or 'both'")
        got = []
        if direction in ("out", "both"):
            got += self._out.get(node, [])
        if direction in ("in", "both"):
            got += self._in.get(node, [])
        return sorted(got, key=lambda e: e.get("seq", 0))

    def sources_for(self, entity: str, hops: int = 0) -> "set[str]":
        """
        Locators for an entity and, optionally, its neighbourhood.

        This is the join back to a corpus: hand the result to a
        ``Knowledge`` store and the answer is the passage the edge came from
        rather than a sentence the graph made up about it.
        """
        self._index()
        nodes = {self._find(entity)} | (self.neighbours(entity, hops) if hops else set())
        out: "set[str]" = set()
        for node in nodes:
            out |= self._src.get(node, set())
        return out

    def communities(self, relations: "tuple[str, ...] | None" = None
                    ) -> "list[set[str]]":
        """
        Groups of entities joined by a chain of edges, largest first.

        Connected components, which is the cheapest useful clustering and the
        one that needs no parameter to argue about. An aggregate question — how
        did a thing change across the corpus — is nearly always a question
        about one of these: on the RFC series the components come out as DNS,
        LDAP, HTTP, TLS and MIME, without anyone naming them.

        ``relations`` restricts which edges hold a component together. Passing
        the asserted ones keeps the components meaningful; letting citations in
        merges everything into one, since every document eventually cites
        every other.
        """
        self._index()
        adj: "dict[str, set[str]]" = defaultdict(set)
        for edge in self._edges:
            if edge.get("dead"):
                continue
            if relations and edge["p"] not in relations:
                continue
            s, o = self._find(edge["s"]), self._find(edge["o"])
            adj[s].add(o)
            adj[o].add(s)

        seen: "set[str]" = set()
        out: "list[set[str]]" = []
        for node in adj:
            if node in seen:
                continue
            stack, group = [node], set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                group.add(cur)
                stack.extend(adj[cur] - seen)
            out.append(group)
        return sorted(out, key=len, reverse=True)

    def path_between(self, a: str, b: str, max_hops: int = 3) -> "list[str] | None":
        """The shortest chain of entities from one to the other, if any."""
        self._index()
        start, goal = self._find(a), self._find(b)
        if start == goal:
            return [start]
        seen, queue = {start}, [[start]]
        for _ in range(max_hops):
            nxt = []
            for chain in queue:
                for node in self._adj.get(chain[-1], set()):
                    if node == goal:
                        return chain + [node]
                    if node not in seen:
                        seen.add(node)
                        nxt.append(chain + [node])
            queue = nxt
            if not queue:
                break
        return None

    # ── shape ────────────────────────────────────────────────────────────
    def manifest(self) -> dict:
        """
        What a reader needs to decide whether to trust this.

        Carried with a pack rather than alongside it, because the two get
        separated. What is deliberately absent is any quality figure the pack
        asserts about itself — those belong to a measurement someone ran, and
        a self-reported score is not one.
        """
        self._index()
        live = [e for e in self._edges if not e.get("dead")]
        return {"version": VERSION,
                "edges": len(live),
                "tombstones": len(self._edges) - len(live),
                "aliases": len(self._aliases),
                "entities": len({self._find(e["s"]) for e in live}
                                | {self._find(e["o"]) for e in live}),
                "relations": sorted({e["p"] for e in live}),
                "with_quote": sum(1 for e in live if e["q"]),
                "with_source": sum(1 for e in live if e["src"])}

    def __len__(self) -> int:
        return sum(1 for e in self._edges if not e.get("dead"))

    def __iter__(self) -> "Iterator[dict]":
        yield from (dict(e) for e in self._edges if not e.get("dead"))

    def __repr__(self) -> str:
        return f"Graph({str(self.path)!r}, {len(self)} edges)"

    def _next_seq(self) -> int:
        return max((int(e.get("seq", -1)) for e in self._edges), default=-1) + 1


# ── the logs ─────────────────────────────────────────────────────────────────

def _read(path: Path) -> "Iterator[dict]":
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue          # a line a crash left half-written


def _append(path: Path, rows: "list[dict]") -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _rewrite(path: Path, rows: "list[dict]") -> None:
    """Only for forgetting: the one operation an append cannot express."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)

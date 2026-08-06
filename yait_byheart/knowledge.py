"""
A corpus beside the conversation: books, documentation, a company's handbook.

``Memory`` already takes outside knowledge through one callable and owns none
of it. This is the other side of that seam — somewhere to put a corpus, with
the same commitments the rest of the package makes: no dependency, no server,
and nothing that has to be running before an answer can be composed.

    from yait_byheart import Memory, Knowledge

    docs = Knowledge("handbook.db")
    docs.add({"text": chunk, "source": "handbook p.12"} for chunk in chunks)

    mem = Memory(budget=20_000, external=docs)

``Knowledge`` is callable, so it drops straight into ``external=``. What comes
back is scored again by the memory against the conversation's own segments —
whatever this returns is a candidate, never a verdict — so a store only has to
be a good recall device, and swapping one for another cannot move the decision
about what deserves the space.

Three tiers, addressed by what you pass:

    Knowledge("memory")                  in-process list, BM25 — up to ~3k chunks
    Knowledge("books.db")                SQLite FTS5 on disk  — the default
    Knowledge("qdrant://host/books")     a service            — not shipped here

The boundary between the first two is not size but **cold start**, measured on
900-character chunks:

    chunks   json.load   fit()    index RAM   FTS5 open   FTS5 query
       100     0.000 s   0.016 s       2 MB     0.000 s      0.1 ms
     1 000     0.001 s   0.122 s      14 MB     0.000 s      0.1 ms
    10 000     0.009 s   1.110 s     113 MB     0.002 s      1.6 ms
    55 000     0.044 s   6.648 s     610 MB     0.011 s      4.4 ms

Persistence was never the problem — reading 40 MB of JSON costs 44 ms.
Building the index is: a hundred books cost 6.6 seconds and 610 MB on every
cold start, against 11 ms for an index that is already on disk. So a file is
the default, and the in-process list is for a corpus small enough that the
difference does not exist, or for tests.

**Volume is only one of three reasons to leave.** The other two fire at any
size. Lexical matching across languages is not weak but impossible — the
Russian word for "memory" shares not one character with it — so a bilingual
corpus needs vectors whether it is twenty pages or a hundred books. And
concurrent writers, replication or per-section access control need a service
even at 200 MB. Choosing a tier by gigabytes alone gets both of those wrong.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Iterator

from .memory import BM25, _W, _scores

__all__ = ["Knowledge", "doc_id"]


def doc_id(text: str, source: str = "") -> str:
    """
    A document's identity, derived from what it is rather than where it sits.

    Deterministic, so ``add`` can be an upsert and a copy can be resumed. A
    hundred-gigabyte migration will fail somewhere in the middle; without a
    stable id the retry appends a second copy of everything it already moved,
    and nothing about the result looks wrong until a search returns the same
    passage twice.
    """
    h = hashlib.sha256()
    h.update(text.encode("utf-8"))
    h.update(b"\0")
    h.update(source.encode("utf-8"))
    return h.hexdigest()[:16]


def _normalise(doc: Any) -> dict:
    """Accept a string or a dict; return a document with an id."""
    if isinstance(doc, str):
        doc = {"text": doc}
    if not isinstance(doc, dict):
        raise TypeError(f"a document is a str or a dict, got {type(doc).__name__}")
    text = str(doc.get("text") or "")
    if not text.strip():
        raise ValueError("a document needs text")
    out = dict(doc)
    out["text"] = text
    out["source"] = str(doc.get("source") or "")
    out["id"] = doc.get("id") or doc_id(text, out["source"])
    return out


class Knowledge:
    """
    A corpus that can be searched, iterated, and copied somewhere else.

    Three methods carry everything. ``add`` writes and upserts, ``search``
    reads, and ``__iter__`` is what makes migration a single line:

        Knowledge("cloud://…").add(Knowledge("local.db"))

    Every pair of backends copies in both directions without either knowing
    the other exists — N adapters rather than N², because the move is
    expressed as iteration instead of as a conversion. It also means a corpus
    can come back *down* a tier: taking fifty thousand documents out of a
    service and into one file is how a laptop, or a function with a cold
    start, gets a working subset.
    """

    def __init__(self, where: "str | Path" = "memory", *, k: int = 10,
                 stem: bool = True) -> None:
        self.where = str(where)
        self.k = k
        self._mem: "list[dict] | None" = None
        self._db: "sqlite3.Connection | None" = None
        self._index: "BM25 | None" = None
        self._dirty = True

        if self.where == "memory":
            self._mem = []
            self._stem = stem
        elif "://" in self.where:
            raise NotImplementedError(
                f"no adapter for {self.where.split('://')[0]!r} ships with "
                f"byheart. A service backend is three methods — add, search "
                f"and __iter__ — and anything implementing them is accepted "
                f"wherever a Knowledge is.")
        else:
            self._db = self._open(Path(self.where))
            self._stem = stem

    # ── the file backend ─────────────────────────────────────────────────
    @staticmethod
    def _open(path: Path) -> sqlite3.Connection:
        """
        Open the store, and refuse clearly when this Python cannot serve it.

        FTS5 is compiled into most builds and not into all of them. Finding
        that out through a SQL error halfway into indexing a corpus is worse
        than finding out at the door, and the message has somewhere to send
        the reader.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(path), check_same_thread=False)
        db.row_factory = sqlite3.Row
        try:
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _probe USING fts5(x)")
            db.execute("DROP TABLE IF EXISTS _probe")
        except sqlite3.OperationalError as exc:
            raise RuntimeError(
                f"this Python's sqlite3 has no FTS5 ({exc}). Use "
                f'Knowledge("memory") for a small corpus, or install a build '
                f"with FTS5 enabled.") from exc

        db.executescript("""
            CREATE TABLE IF NOT EXISTS docs(
                id     TEXT PRIMARY KEY,
                text   TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                meta   TEXT NOT NULL DEFAULT '{}',
                vec    BLOB
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS fts
                USING fts5(text, content='docs', content_rowid='rowid');

            CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
                INSERT INTO fts(rowid, text) VALUES (new.rowid, new.text);
            END;
            CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
                INSERT INTO fts(fts, rowid, text)
                    VALUES ('delete', old.rowid, old.text);
            END;
            CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
                INSERT INTO fts(fts, rowid, text)
                    VALUES ('delete', old.rowid, old.text);
                INSERT INTO fts(rowid, text) VALUES (new.rowid, new.text);
            END;
        """)
        db.commit()
        return db

    # ── writing ──────────────────────────────────────────────────────────
    def add(self, docs: "Iterable[Any] | Knowledge", *, batch: int = 500) -> int:
        """
        Write documents, replacing any already stored under the same id.

        Takes an *iterable*, consumed lazily and committed in batches, so a
        corpus larger than memory can be written — and so the same call can
        take another ``Knowledge`` and copy it:

            Knowledge("subset.db").add(islice(big, 50_000))

        Returns how many documents were written.
        """
        rows, n = [], 0
        for doc in docs:
            rows.append(_normalise(doc))
            if len(rows) >= batch:
                n += self._flush(rows)
                rows = []
        n += self._flush(rows)
        self._dirty = True
        return n

    def _flush(self, rows: "list[dict]") -> int:
        if not rows:
            return 0
        if self._mem is not None:
            by_id = {d["id"]: d for d in self._mem}
            by_id.update({d["id"]: d for d in rows})
            self._mem = list(by_id.values())
            return len(rows)

        payload = [(d["id"], d["text"], d["source"],
                    json.dumps({k: v for k, v in d.items()
                                if k not in ("id", "text", "source", "vec")},
                               ensure_ascii=False),
                    d.get("vec"))
                   for d in rows]
        # REPLACE rather than INSERT OR IGNORE: re-adding a document whose
        # text is unchanged but whose metadata moved on should update it,
        # and the id is a function of the text, so identity is preserved.
        self._db.executemany(
            "INSERT INTO docs(id, text, source, meta, vec) VALUES (?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET "
            "text=excluded.text, source=excluded.source, "
            "meta=excluded.meta, vec=excluded.vec",
            payload)
        self._db.commit()
        return len(rows)

    def delete(self, doc_ids: "Iterable[str]") -> int:
        ids = list(doc_ids)
        if self._mem is not None:
            before = len(self._mem)
            self._mem = [d for d in self._mem if d["id"] not in set(ids)]
            self._dirty = True
            return before - len(self._mem)
        cur = self._db.executemany("DELETE FROM docs WHERE id = ?",
                                   [(i,) for i in ids])
        self._db.commit()
        self._dirty = True
        return cur.rowcount if cur.rowcount and cur.rowcount > 0 else len(ids)

    # ── reading ──────────────────────────────────────────────────────────
    def search(self, query: str, k: "int | None" = None) -> "list[dict]":
        """
        The best ``k`` documents for a query, each carrying ``text`` and
        ``source``.

        The score is deliberately **not** returned. It would be read as a
        judgement, and it is not one: the memory rescores every candidate
        against the conversation's own segments in a single index, because a
        number from one corpus and a number from another are not on one scale.
        A store's job is recall.
        """
        k = self.k if k is None else k
        if k <= 0:
            return []
        if self._mem is not None:
            return self._search_memory(query, k)
        return self._search_file(query, k)

    def _search_memory(self, query: str, k: int) -> "list[dict]":
        # Documents that match nothing are dropped, not merely ranked last.
        # ``BM25.rank`` orders the whole corpus, so taking the top k would
        # return k documents for a query sharing no word with any of them —
        # while the file backend returns none, because FTS5 answers only with
        # rows that matched. Two tiers quietly disagreeing about what "no
        # results" means is the sort of difference that survives every test
        # written against one of them.
        if not self._mem:
            return []
        if self._dirty or self._index is None:
            self._index = BM25(stem=self._stem).fit([d["text"] for d in self._mem])
            self._dirty = False
        scores = _scores(self._index, query)
        order = sorted(range(len(self._mem)), key=lambda i: -scores[i])
        return [self._mem[i] for i in order[:k] if scores[i] > 0]

    def _search_file(self, query: str, k: int) -> "list[dict]":
        match = _fts_query(query)
        if not match:
            return []
        rows = self._db.execute(
            "SELECT d.id, d.text, d.source, d.meta FROM fts "
            "JOIN docs d ON d.rowid = fts.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts) LIMIT ?",
            (match, k)).fetchall()
        return [_row_to_doc(r) for r in rows]

    def __call__(self, query: str) -> "list[dict]":
        """
        The shape ``Memory(external=…)`` expects, so a store plugs in as is.

        Nothing is decided here. The memory admits outside material only when
        it beats what the conversation itself turned up — a comparison rather
        than a threshold, which rejects 92 % of irrelevant material and admits
        89 % of what is needed. Handing back candidates keeps that intact.
        """
        return self.search(query)

    def __iter__(self) -> "Iterator[dict]":
        """Every document, in insertion order. The primitive migration is made of."""
        if self._mem is not None:
            yield from list(self._mem)
            return
        for row in self._db.execute(
                "SELECT id, text, source, meta FROM docs ORDER BY rowid"):
            yield _row_to_doc(row)

    def __len__(self) -> int:
        if self._mem is not None:
            return len(self._mem)
        return self._db.execute("SELECT count(*) FROM docs").fetchone()[0]

    def __repr__(self) -> str:
        return f"Knowledge({self.where!r}, {len(self)} docs)"

    def close(self) -> None:
        if self._db is not None:
            self._db.close()


# ── helpers ──────────────────────────────────────────────────────────────────

def _row_to_doc(row) -> dict:
    doc = {"id": row["id"], "text": row["text"], "source": row["source"]}
    try:
        doc.update(json.loads(row["meta"]) or {})
    except (json.JSONDecodeError, TypeError, IndexError, KeyError):
        pass
    return doc


def _fts_query(query: str) -> str:
    """
    A user's question as something FTS5 will accept.

    MATCH is a query language, not a string: quotes, ``NEAR``, ``*``, ``-`` and
    a bare ``AND`` all mean something, and a question that happens to contain
    one raises OperationalError instead of returning results — a search that
    crashes on the word "and" is not a search. Words are extracted, quoted and
    joined with OR, which is what a bag-of-words query means anyway; bm25()
    then does the ranking that the operators would have been a crude proxy for.
    """
    words = _W.findall(query.lower())
    return " OR ".join(f'"{w}"' for w in words if w)

"""
A knowledge pack: a corpus and its structure, as files somebody else can use.

The thing that makes this possible is not in this module. Reading a graph
costs no model call, so the hundred-and-first copy of a pack costs bandwidth
and nothing else — a **good**, not a service. If retrieval needed a model,
every recipient would need a key and would pay per question, and the only
shippable form would be an account.

    from yait_byheart import Graph, pack

    pack.write("physics-pack/", graph, corpus=knowledge,
               about="arXiv hep-th, 2020-2026", by="yaitio")

    pack.verify("physics-pack/")     # before trusting one you did not build
    g = pack.read("physics-pack/")

Four files, and which of them you ship is the licensing decision:

    manifest.json   what this is, who built it, and a digest of every file
    edges.jsonl     the structure — no quoted text at all
    quotes.jsonl    the sentence each edge came from, keyed by its seq
    aliases.jsonl   which surface forms name one thing

**Leave out `quotes.jsonl` and the pack is index-only.** It then contains no
text from the source at all — entity names, relations and locators pointing
into a corpus the recipient already holds. That is a citation apparatus rather
than a reproduction, and it is the form that can be distributed for a corpus
somebody else owns. It is a file you omit, not a different format and not a
rebuild: the reason quotes live apart instead of as a field on the edge.

**Integrity is the manifest.** Every file is digested, and the edges carry a
chain: each edge's digest includes the previous one, so removing a line from
the middle breaks every digest after it. Deleting a *record* is what a
tampered pack does — a pack that merely disagrees with you is allowed to.

What this deliberately does not do is sign. A real signature needs public-key
crypto, which needs a dependency this package does not take, and a shared
secret would be worse than nothing because it would look like a signature.
Publish `manifest.json`'s own digest wherever you publish the pack — the same
discipline as a checksum beside a download — and `verify` compares against it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

__all__ = ["write", "read", "verify", "digest_of"]

FORMAT = 1
FILES = ("edges.jsonl", "quotes.jsonl", "aliases.jsonl")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def _chain(edges: "list[dict]") -> str:
    """
    One digest over every edge, in order, each folded into the next.

    A per-file checksum catches a changed line. This catches a *removed* one:
    the digest of edge N includes the digest of edge N-1, so a deletion in the
    middle changes every value after it and the final digest cannot be
    reproduced without the missing record. Which is the attack worth catching
    — a pack that states something you disagree with is not tampering, and a
    pack quietly missing what it found is.
    """
    running = b""
    for edge in edges:
        body = json.dumps({k: edge[k] for k in sorted(edge) if k != "q"},
                          ensure_ascii=False, sort_keys=True).encode()
        running = hashlib.sha256(running + body).digest()
    return running.hex()


# ── writing ──────────────────────────────────────────────────────────────────

def write(path: "str | Path", graph, *, corpus=None, about: str = "",
          by: str = "", licence: str = "", quotes: bool = True,
          extra: "dict | None" = None) -> dict:
    """
    Write a pack, and return the manifest it wrote.

    ``quotes=False`` produces the index-only form: no sentence from the source
    is written anywhere. ``corpus`` is optional and is recorded by name and
    size rather than copied — a pack points into a corpus, and shipping the
    corpus is a separate decision with separate rights.
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)

    edges = [dict(e) for e in graph]                 # live edges only
    aliases = [dict(a) for a in getattr(graph, "_aliases", [])]

    with (out / "edges.jsonl").open("w", encoding="utf-8") as fh:
        for edge in edges:
            fh.write(json.dumps({k: v for k, v in edge.items() if k != "q"},
                                ensure_ascii=False) + "\n")
    with (out / "quotes.jsonl").open("w", encoding="utf-8") as fh:
        if quotes:
            for edge in edges:
                if edge.get("q"):
                    fh.write(json.dumps({"seq": edge.get("seq"),
                                         "q": edge["q"]},
                                        ensure_ascii=False) + "\n")
    with (out / "aliases.jsonl").open("w", encoding="utf-8") as fh:
        for alias in aliases:
            fh.write(json.dumps(alias, ensure_ascii=False) + "\n")

    manifest = {
        "format": FORMAT,
        "about": about,
        "by": by,
        "licence": licence,
        "index_only": not quotes,
        "counts": {"edges": len(edges), "aliases": len(aliases),
                   "entities": len({e["s"] for e in edges}
                                   | {e["o"] for e in edges}),
                   "relations": sorted({e["p"] for e in edges}),
                   "with_quote": sum(1 for e in edges if e.get("q")) if quotes else 0},
        "corpus": ({"passages": len(corpus), "kind": type(corpus).__name__}
                   if corpus is not None else None),
        "chain": _chain(edges),
        "files": {},
        **(extra or {}),
    }
    # Digest the files after they are written, and the manifest last — its own
    # digest is what a publisher puts beside the download.
    for name in FILES:
        manifest["files"][name] = _sha(out / name)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


# ── reading ──────────────────────────────────────────────────────────────────

def read(path: "str | Path", into: "str | Path | None" = None):
    """
    Load a pack into a :class:`~.graph.Graph`.

    ``into`` is where the graph's own logs are written; by default the pack's
    own ``edges.jsonl`` is used in place, so reading a pack you trust costs no
    copy. Quotes are folded back onto their edges when the file is present.
    """
    from .graph import Graph

    src = Path(path)
    quotes = {}
    qfile = src / "quotes.jsonl"
    if qfile.exists():
        for line in qfile.open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    row = json.loads(line)
                    quotes[row.get("seq")] = row.get("q", "")
                except json.JSONDecodeError:
                    continue

    target = Path(into) if into else src / "edges.jsonl"
    graph = Graph(target)
    if into:
        edges = []
        for line in (src / "edges.jsonl").open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    edges.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        graph.add(edges)
    for edge in graph._edges:
        if edge.get("seq") in quotes:
            edge["q"] = quotes[edge["seq"]]

    afile = src / "aliases.jsonl"
    if afile.exists() and not into:
        graph.alias_path = afile
        graph._load()
        for edge in graph._edges:
            if edge.get("seq") in quotes:
                edge["q"] = quotes[edge["seq"]]
    return graph


def verify(path: "str | Path", expect: str = "") -> dict:
    """
    Check a pack against its own manifest, and the manifest against you.

    Returns a report rather than raising: a reader usually wants to know
    *which* part disagrees. ``ok`` is true only when every file matches its
    digest and the edge chain reproduces.

    ``expect`` is the manifest digest you obtained from wherever the pack was
    announced. Without it this proves the pack is internally consistent, which
    a careful forger can also arrange; with it, it proves the pack is the one
    that was published.
    """
    src = Path(path)
    report = {"ok": False, "format": None, "files": {}, "chain": None,
              "manifest": None, "problems": []}
    mfile = src / "manifest.json"
    if not mfile.exists():
        report["problems"].append("no manifest.json")
        return report

    manifest = json.loads(mfile.read_text(encoding="utf-8"))
    report["format"] = manifest.get("format")
    if manifest.get("format") != FORMAT:
        report["problems"].append(
            f"format {manifest.get('format')}, this reader knows {FORMAT}")

    for name, want in (manifest.get("files") or {}).items():
        here = src / name
        if not here.exists():
            report["files"][name] = "missing"
            # An absent quotes file is the index-only form, not damage.
            if not (name == "quotes.jsonl" and manifest.get("index_only")):
                report["problems"].append(f"{name} is missing")
            continue
        got = _sha(here)
        report["files"][name] = "ok" if got == want else "CHANGED"
        if got != want:
            report["problems"].append(f"{name} does not match its digest")

    edges = []
    efile = src / "edges.jsonl"
    if efile.exists():
        for line in efile.open(encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    edges.append(json.loads(line))
                except json.JSONDecodeError:
                    report["problems"].append("edges.jsonl has a broken line")
    got_chain = _chain(edges)
    report["chain"] = "ok" if got_chain == manifest.get("chain") else "BROKEN"
    if report["chain"] != "ok":
        report["problems"].append(
            "the edge chain does not reproduce — a record was removed or reordered")

    report["manifest"] = digest_of(src)
    if expect:
        if report["manifest"] != expect:
            report["problems"].append(
                "this is not the manifest that was published")
        else:
            report["published"] = True

    report["ok"] = not report["problems"]
    return report


def digest_of(path: "str | Path") -> str:
    """The pack's identity: the digest of its manifest. Publish this."""
    return _sha(Path(path) / "manifest.json")

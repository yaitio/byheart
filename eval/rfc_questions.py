"""
The phase-0 question set: what the corpus is asked, and what must be found.

Ninety questions in three classes, and the classes are the point. A study run
on one kind of question answers only about that kind, and the kind everyone
picks — the answer sits in one passage — is the kind plain retrieval already
handles. Reporting the three pooled would hide exactly the effect the graph
exists to produce.

    local       the answer is in one passage
    multihop    it takes two documents that do not mention each other
    aggregate   no passage holds it; it is a property of the whole set

Half of the multihop and aggregate questions are **derived from the corpus's
own answer key** — the `Updates:` and `Obsoletes:` headers — so their evidence
is correct by construction rather than by my judgement, and I am an interested
party here. The other half are written by hand, which is more varied and less
safe. Every question records which it is, so the two halves can be scored
apart and a difference between them is visible instead of averaged away.

**Every evidence locator is verified to exist in the store before the set is
written.** A gold passage that is not there marks a question unanswerable and
scores every arm as failing it, which reads as a hard question rather than as
a broken one.

    python eval/rfc_questions.py --build      # generate, verify, freeze
    python eval/rfc_questions.py --show mh    # inspect one class

The set is frozen with a hash of its own content. Once a graph exists, a
question it stumbles on stops being "poorly worded" and starts being a result;
the hash is what makes that a rule rather than an intention. Sixty questions
are for development and thirty are held back, opened once, at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HERE = Path(__file__).resolve().parent
STORE = HERE / "data" / "rfc.db"
EDGES = HERE / "data" / "rfc_edges.json"
OUT = HERE / "data" / "rfc_questions.json"

SEED = 20260806          # fixed, so "the set" means one set


# ── the corpus, as the generator sees it ─────────────────────────────────────

class Corpus:
    def __init__(self, path: Path = STORE) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.sections: "dict[int, dict[str, str]]" = defaultdict(dict)
        self.locators: set = set()
        for row in self.db.execute("SELECT DISTINCT source FROM docs"):
            src = row["source"]
            self.locators.add(src)
            m = re.match(r"RFC (\d+) §(.*)", src)
            if m:
                self.sections[int(m.group(1))][_title(m.group(2))] = src

    def has(self, locator: str) -> bool:
        return locator in self.locators

    def title_of(self, rfc: int, title: str) -> "str | None":
        return self.sections.get(rfc, {}).get(title)


def _title(section: str) -> str:
    """`15.5.14 413 Content Too Large` → `413 content too large`."""
    return re.sub(r"^[\d.]+\s*", "", section).strip().lower()


# ── derived from the answer key ──────────────────────────────────────────────

def multihop_from_edges(corpus: Corpus, edges: list, want: int) -> list:
    """
    Questions whose answer needs a document the question cannot name.

    Built on one shape: a section exists in both a document and the one that
    replaced it, and the question names only the **older** one. Answering it
    means finding which document obsoleted that one — a fact stated in the
    newer document's header and nowhere in the older — and then its section.
    Lexical retrieval is pulled the wrong way by construction: every term in
    the question points at the document that does not hold the answer.
    """
    rng = random.Random(SEED)
    by_old: "dict[int, list]" = defaultdict(list)
    for new, rel, old in edges:
        if rel != "obsoletes":
            continue
        shared = (corpus.sections.get(new, {}).keys()
                  & corpus.sections.get(old, {}).keys())
        for title in shared:
            # A section title long enough to be a subject, and not apparatus.
            if len(title) > 10 and not _apparatus(title):
                by_old[(new, old)].append(title)

    out = []
    for (new, old), titles in sorted(by_old.items()):
        rng.shuffle(titles)
        for title in titles[:2]:
            here, there = corpus.title_of(old, title), corpus.title_of(new, title)
            if not (here and there):
                continue
            out.append({
                "class": "multihop", "origin": "edge",
                "question": f"RFC {old} has a section on {title!r}. That "
                            f"document has since been obsoleted — which RFC "
                            f"replaced it, and what does its corresponding "
                            f"section say?",
                "evidence": [there],
                "also_relevant": [here],
                "answer": f"RFC {new} obsoletes RFC {old}; see {there}.",
            })
    rng.shuffle(out)
    return out[:want]


def aggregate_from_edges(corpus: Corpus, edges: list, want: int) -> list:
    """
    Questions about the shape of the corpus, which no passage states.

    A revision chain is the clearest case: three or four documents each
    declaring what it replaced, with the answer distributed across all their
    headers and written down nowhere. Retrieval returns the passages about the
    subject; the count and the order are not in any of them.
    """
    succ = {old: new for new, rel, old in edges if rel == "obsoletes"}
    chains = []
    for old in succ:
        if old in succ.values():
            continue                                   # not the head
        chain, cur = [old], old
        while cur in succ:
            cur = succ[cur]
            if cur in chain:
                break
            chain.append(cur)
        if len(chain) >= 3:
            chains.append(chain)

    out = []
    for chain in sorted(chains, key=len, reverse=True):
        heads = [corpus.title_of(n, "front") or f"RFC {n} §front" for n in chain]
        heads = [h for h in heads if corpus.has(h)]
        if len(heads) < 3:
            continue
        out.append({
            "class": "aggregate", "origin": "edge",
            "question": f"RFC {chain[0]} was replaced, and its replacement was "
                        f"replaced in turn. List the whole chain of documents "
                        f"in order, up to the one currently in force.",
            "evidence": heads,
            "answer": " → ".join(f"RFC {n}" for n in chain),
        })
    return out[:want]


def _apparatus(title: str) -> bool:
    return any(w in title for w in (
        "reference", "acknowledg", "contents", "author", "index",
        "iana consideration", "security consideration", "introduction",
        "terminology", "notation", "conventions", "abstract", "appendix",
        "full copyright", "intellectual property", "changes"))


# ── written by hand ──────────────────────────────────────────────────────────
#
# Each was checked against the passage it points at. They are less uniform
# than the derived ones and less safe: the derived questions cannot be wrong
# about which document holds the answer, and these rest on my reading. That is
# the trade the `origin` field exists to keep visible.

HAND: "list[dict]" = [
    # ── local ────────────────────────────────────────────────────────────
    {"class": "local", "origin": "hand",
     "question": "Which HTTP status code indicates that the request content is "
                 "larger than the server is willing to process, in the current "
                 "HTTP semantics specification?",
     "evidence": ["RFC 9110 §15.5.14 413 Content Too Large"],
     "answer": "413 Content Too Large."},
    {"class": "local", "origin": "hand",
     "question": "What is the maximum length of a single label in a domain name?",
     "evidence": ["RFC 1035 §2.3.4 Size limits"],
     "answer": "63 octets."},
    {"class": "local", "origin": "hand",
     "question": "Which HTTP status code was introduced for a request whose "
                 "header fields are too large?",
     "evidence": ["RFC 6585 §5 431 Request Header Fields Too Large"],
     "answer": "431 Request Header Fields Too Large."},
    {"class": "local", "origin": "hand",
     "question": "In TLS 1.3, which cipher suites must an implementation "
                 "support?",
     "evidence": ["RFC 8446 §9.1 Mandatory-to-Implement Cipher Suites"],
     "answer": "TLS_AES_128_GCM_SHA256 is mandatory; "
               "TLS_AES_256_GCM_SHA384 and TLS_CHACHA20_POLY1305_SHA256 "
               "should be supported."},
    {"class": "local", "origin": "hand",
     "question": "What is the maximum total length of a domain name, encoded?",
     "evidence": ["RFC 1035 §2.3.4 Size limits"],
     "answer": "255 octets."},
    {"class": "local", "origin": "hand",
     "question": "In an HTTP URL, which port is assumed when none is given?",
     "evidence": ["RFC 1738 §3.3 HTTP"], "answer": "80."},
    {"class": "local", "origin": "hand",
     "question": "Which service port is assigned to SMTP?",
     "evidence": ["RFC 821 §4 THE SMTP SPECIFICATIONS"], "answer": "Port 25."},
    {"class": "local", "origin": "hand",
     "question": "If an upper-layer protocol does not choose a time-to-live "
                 "for multicast IP datagrams, what should it default to?",
     "evidence": ["RFC 1112 §6.1 Extensions to the IP Service Interface"],
     "answer": "1, so that multicasting beyond a single network is an "
               "explicit choice."},
    {"class": "local", "origin": "hand",
     "question": "What is the longest a MIME encoded-word may be, counting "
                 "charset, encoding and delimiters?",
     "evidence": ["RFC 1522 §2 Syntax of encoded-words"],
     "answer": "75 characters."},
    {"class": "local", "origin": "hand",
     "question": "Which status code says the server is satisfying a range "
                 "request by sending part of the representation?",
     "evidence": ["RFC 7233 §4.1 206 Partial Content"],
     "answer": "206 Partial Content."},
    {"class": "local", "origin": "hand",
     "question": "What minimum buffer size must a protocol allow for a "
                 "language tag?",
     "evidence": ["RFC 5646 §4.4.1 Working with Limited Buffer Sizes"],
     "answer": "At least 35 characters."},
    {"class": "local", "origin": "hand",
     "question": "How many host addresses does a class C network hold, and "
                 "how many a class B?",
     "evidence": ["RFC 1519 §1 Problem, Goal, and Motivation"],
     "answer": "254 and 65534."},
    {"class": "local", "origin": "hand",
     "question": "When a message carries no Content-Type header field, which "
                 "content type is assumed?",
     "evidence": ["RFC 1521 §4 The Content-Type Header Field"],
     "answer": "text/plain with charset=us-ascii."},
    {"class": "local", "origin": "hand",
     "question": "Which nonce length should an AEAD implementation support?",
     "evidence": ["RFC 5116 §3.2 Recommended Nonce Formation"],
     "answer": "12 octets, with a four-octet counter field."},
    {"class": "local", "origin": "hand",
     "question": "In an LDAP object class definition, which kind applies when "
                 "none is stated?",
     "evidence": ["RFC 4512 §4.1.1 Object Class Definitions"],
     "answer": "STRUCTURAL."},
    {"class": "local", "origin": "hand",
     "question": "What retransmission timer does the EAP specification "
                 "suggest?",
     "evidence": ["RFC 2284 §2.2.1 Request and Response"],
     "answer": "6 seconds."},
    {"class": "local", "origin": "hand",
     "question": "In the DS record wire format, which digest algorithm does "
                 "value 1 denote?",
     "evidence": ["RFC 3658 §2.4 Wire Format of the DS record"],
     "answer": "SHA-1."},
    {"class": "local", "origin": "hand",
     "question": "How is an unknown complete length written in a "
                 "Content-Range header field?",
     "evidence": ["RFC 9110 §14.4 Content-Range"],
     "answer": "With an asterisk, as in `bytes 42-1233/*`."},
    {"class": "local", "origin": "hand",
     "question": "In the gzip header, what default value is given to the OS "
                 "field?",
     "evidence": ["RFC 1952 §2 Detailed specification"],
     "answer": "255."},
    {"class": "local", "origin": "hand",
     "question": "How long must a header-field registration template be left "
                 "for discussion before it goes to IANA?",
     "evidence": ["RFC 3864 §4.3 Submission of Registration"],
     "answer": "At least two weeks."},
    {"class": "local", "origin": "hand",
     "question": "What is the default value of the version parameter for the "
                 "application/pkix-cert media type?",
     "evidence": ["RFC 2585 §4.1 application/pkix-cert"],
     "answer": '"1".'},

    # ── multihop ─────────────────────────────────────────────────────────
    {"class": "multihop", "origin": "hand",
     "question": "The status code that RFC 2068 called 'Request Entity Too "
                 "Large' has been renamed. What is it called now, and in which "
                 "document?",
     "evidence": ["RFC 9110 §15.5.14 413 Content Too Large"],
     "also_relevant": ["RFC 2068 §10.4.14 413 Request Entity Too Large"],
     "answer": "413 Content Too Large, in RFC 9110."},

    # ── aggregate ────────────────────────────────────────────────────────
    #
    # These six are the ones that test whether the corpus helps beyond what
    # its headers already state. The edge-derived aggregate questions ask for
    # a revision chain, which is exactly what an Obsoletes: edge encodes — a
    # graph built on those edges answers them almost tautologically. These ask
    # what *changed*, which is in the prose and in no header.
    {"class": "aggregate", "origin": "hand",
     "question": "Across the corpus, how did the specification of mandatory "
                 "cipher suites change between the TLS versions present?",
     "evidence": ["RFC 5246 §9 Mandatory Cipher Suites",
                  "RFC 8446 §9.1 Mandatory-to-Implement Cipher Suites"],
     "answer": "TLS 1.2 mandates TLS_RSA_WITH_AES_128_CBC_SHA; TLS 1.3 "
               "replaces the suite list entirely and mandates "
               "TLS_AES_128_GCM_SHA256."},
    {"class": "aggregate", "origin": "hand",
     "question": "Status code 413 has been renamed more than once. Give the "
                 "names it has carried, in order, across the HTTP "
                 "specifications in this corpus.",
     "evidence": ["RFC 2068 §10.4.14 413 Request Entity Too Large",
                  "RFC 7231 §6.5.11 413 Payload Too Large",
                  "RFC 9110 §15.5.14 413 Content Too Large"],
     "answer": "Request Entity Too Large (RFC 2068) → Payload Too Large "
               "(RFC 7231) → Content Too Large (RFC 9110)."},
    {"class": "aggregate", "origin": "hand",
     "question": "Which side of a TLS connection sends the Certificate Verify "
                 "message, and did that change across the TLS versions in the "
                 "corpus?",
     "evidence": ["RFC 2246 §7.4.8 Certificate verify",
                  "RFC 5246 §7.4.8 Certificate Verify",
                  "RFC 8446 §4.4.3 Certificate Verify"],
     "answer": "In TLS 1.0 and 1.2 it verifies a *client* certificate and is "
               "sent only by the client. TLS 1.3 generalises it to either "
               "endpoint proving possession of its private key, and the "
               "server sends it too."},
    {"class": "aggregate", "origin": "hand",
     "question": "How does TLS 1.3 change the way a peer indicates which "
                 "signature algorithms it accepts, compared with TLS 1.2?",
     "evidence": ["RFC 5246 §7.4.1.4.1 Signature Algorithms",
                  "RFC 8446 §4.2.3 Signature Algorithms"],
     "answer": "TLS 1.2 sends one list of hash/signature pairs in preference "
               "order. TLS 1.3 splits it into two extensions — "
               "signature_algorithms for handshake signatures and "
               "signature_algorithms_cert for signatures in certificates."},
    {"class": "aggregate", "origin": "hand",
     "question": "Did the analysis of replay attacks against Digest "
                 "authentication change between the two specifications that "
                 "cover it?",
     "evidence": ["RFC 2069 §3.2 Replay Attacks",
                  "RFC 2617 §4.5 Replay Attacks"],
     "answer": "No — the reasoning is carried over essentially unchanged; a "
               "replay of a simple GET gains the eavesdropper nothing they "
               "have not already seen."},
    {"class": "aggregate", "origin": "hand",
     "question": "Compare how the handshake is organised in the TLS "
                 "generations present in the corpus.",
     "evidence": ["RFC 2246 §7 The TLS Handshake Protocol",
                  "RFC 5246 §7.4 Handshake Protocol",
                  "RFC 8446 §4 Handshake Protocol"],
     "answer": "TLS 1.0 and 1.2 share a multi-round-trip structure with a "
               "separate change-cipher-spec step; TLS 1.3 restructures it "
               "into one round trip with encryption starting after the "
               "server's first flight."},

    # ── the second batch, written to give the class enough questions to
    # conclude anything. Four of them cannot carry a verdict, and the class
    # exists to test whether structure helps beyond what it trivially encodes.
    {"class": "aggregate", "origin": "hand",
     "question": "How did the treatment of 1xx status codes change between "
                 "the earliest and the current HTTP specification?",
     "evidence": ["RFC 1945 §9.1 Informational 1xx",
                  "RFC 9110 §15.2 Informational 1xx"],
     "answer": "HTTP/1.0 defined none and merely noted they might be useful "
               "for experiments; the current specification forbids sending a "
               "1xx response to an HTTP/1.0 client outright."},
    {"class": "aggregate", "origin": "hand",
     "question": "What does a server send with a 4xx response, and how has "
                 "the wording of that requirement changed across the HTTP "
                 "specifications here?",
     "evidence": ["RFC 1945 §9.4 Client Error 4xx",
                  "RFC 9110 §15.5 Client Error 4xx"],
     "answer": "An explanation of the error, except to a HEAD request. HTTP/1.0 "
               "called it an *entity* and said the server *should* include it; "
               "the current text calls it a *representation* and uses the "
               "normative SHOULD."},
    {"class": "aggregate", "origin": "hand",
     "question": "Content codings are applied to what, according to the HTTP "
                 "specifications in the corpus? Trace the wording across all "
                 "of them.",
     "evidence": ["RFC 1945 §3.5 Content Codings",
                  "RFC 2616 §3.5 Content Codings",
                  "RFC 7231 §3.1.2.1 Content Codings",
                  "RFC 9110 §8.4.1 Content Codings"],
     "answer": "Three different nouns in four documents: a *resource* in "
               "HTTP/1.0, an *entity* in HTTP/1.1, and a *representation* from "
               "RFC 7231 onward — the wider separation of a resource from its "
               "representations, visible in one sentence."},
    {"class": "aggregate", "origin": "hand",
     "question": "Does the corpus define a replay attack once, or does the "
                 "meaning depend on where you look?",
     "evidence": ["RFC 2069 §3.2 Replay Attacks",
                  "RFC 3552 §3.3.1 Replay Attacks"],
     "answer": "Two scopes. The security-guidelines document gives the general "
               "case — an attacker records messages and plays them back, "
               "without needing to understand them. The Digest authentication "
               "text analyses one instance of it and argues a replayed GET "
               "gains the eavesdropper nothing."},
    {"class": "aggregate", "origin": "hand",
     "question": "Which characters may a language tag contain, and did that "
                 "loosen or tighten between the specifications in the corpus?",
     "evidence": ["RFC 1766 §7 Character set considerations",
                  "RFC 5646 §7 Character Set Considerations"],
     "answer": "It tightened into a rule. The earlier text says codes *may "
               "always* be expressed in the US-ASCII repertoire (a-z); the "
               "later one *requires* only A-Z, a-z, 0-9 and hyphen-minus, so "
               "the composition of a tag raises no character-set issue at all."},
    {"class": "aggregate", "origin": "hand",
     "question": "Did the internationalization requirements change between the "
                 "two WebDAV specifications in the corpus?",
     "evidence": ["RFC 2518 §16 Internationalization Considerations",
                  "RFC 4918 §19 Internationalization Considerations"],
     "answer": "No. Both comply with the IETF Character Set Policy of RFC 2277 "
               "and locate human-readable fields in the same two places — a "
               "property value or an error message in a response body. The "
               "section moved number and kept its content."},
    {"class": "aggregate", "origin": "hand",
     "question": "Track how the description of the 3xx class of status codes "
                 "developed across the HTTP specifications present.",
     "evidence": ["RFC 1945 §9.3 Redirection 3xx",
                  "RFC 2616 §10.3 Redirection 3xx",
                  "RFC 9110 §15.4 Redirection 3xx"],
     "answer": "The sentence is inherited nearly verbatim: HTTP/1.0's lower-case "
               "'may' becomes the normative MAY in HTTP/1.1, and the current "
               "text keeps the opening and adds an explicit taxonomy of "
               "redirect types."},
    {"class": "aggregate", "origin": "hand",
     "question": "What happened to the severity level carried by a TLS alert "
                 "across the TLS versions in the corpus?",
     "evidence": ["RFC 2246 §7.2 Alert protocol",
                  "RFC 8446 §6 Alert Protocol"],
     "answer": "In TLS 1.0 an alert conveys severity and a description, and a "
               "fatal level terminates the connection immediately. In TLS 1.3 "
               "the severity became a legacy field retained only for "
               "compatibility, and alerts are encrypted like other messages."},
    {"class": "aggregate", "origin": "hand",
     "question": "When may a server ask the client for a certificate, and "
                 "where does that message sit in the handshake, across the "
                 "TLS versions here?",
     "evidence": ["RFC 2246 §7.4.4 Certificate request",
                  "RFC 8446 §4.3.2 Certificate Request"],
     "answer": "Optional in both. In TLS 1.0 it immediately follows the Server "
               "Key Exchange, or the Server Certificate when that is absent; "
               "in TLS 1.3 it MUST follow EncryptedExtensions and carries a "
               "certificate_request_context and extensions."},
    {"class": "aggregate", "origin": "hand",
     "question": "Where does HTTP take its definition of 'character set' from, "
                 "and did that source change between the specifications in the "
                 "corpus?",
     "evidence": ["RFC 1945 §3.4 Character Sets",
                  "RFC 2616 §3.4 Character Sets"],
     "answer": "From MIME, and it did not change — both take the same "
               "definition, describing a method used with tables to convert "
               "octets into characters."},
]


# ── assembly ─────────────────────────────────────────────────────────────────

def verify(questions: list, corpus: Corpus) -> "tuple[list, list]":
    """Keep only questions whose every gold locator is really in the store."""
    good, bad = [], []
    for q in questions:
        missing = [e for e in q["evidence"] if not corpus.has(e)]
        (bad if missing else good).append({**q, "missing": missing} if missing else q)
    return good, bad


def build(multihop: int = 100, aggregate: int = 30) -> dict:
    """
    Assemble, verify and freeze.

    The multihop target is deliberately larger than the others. A paired test
    counts only the questions where two arms disagree, and at twenty of them
    the graph moved three — a real doubling of the class that no honest test
    could call. The material is there (186 edges carry a section both
    documents share), so the sample size is a choice, and a class that cannot
    reach a verdict is a class not worth running.
    """
    corpus = Corpus()
    edges = json.loads(EDGES.read_text())["edges_inside"]

    derived = (multihop_from_edges(corpus, edges, multihop)
               + aggregate_from_edges(corpus, edges, aggregate))
    hand, bad_hand = verify(HAND, corpus)
    good, bad = verify(derived, corpus)
    bad += bad_hand

    pool = good + hand
    for i, q in enumerate(sorted(pool, key=lambda q: (q["class"], q["origin"]))):
        q["id"] = f"{q['class'][:2]}-{i:03d}"

    rng = random.Random(SEED)
    by_class = defaultdict(list)
    for q in pool:
        by_class[q["class"]].append(q)
    dev, holdout = [], []
    for cls, qs in sorted(by_class.items()):
        rng.shuffle(qs)
        cut = len(qs) * 2 // 3
        dev += qs[:cut]
        holdout += qs[cut:]

    body = json.dumps({"dev": dev, "holdout": holdout}, sort_keys=True)
    return {
        "seed": SEED,
        "hash": hashlib.sha256(body.encode()).hexdigest()[:16],
        "counts": {c: len(v) for c, v in sorted(by_class.items())},
        "origins": {o: sum(1 for q in pool if q["origin"] == o)
                    for o in ("edge", "hand")},
        "unverifiable": bad,
        "dev": dev,
        "holdout": holdout,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--show", default="")
    args = ap.parse_args()

    if args.build:
        got = build()
        OUT.write_text(json.dumps(got, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print(f"hash {got['hash']}   seed {got['seed']}")
        print(f"classes  {got['counts']}")
        print(f"origins  {got['origins']}")
        print(f"dev {len(got['dev'])}   holdout {len(got['holdout'])}   "
              f"(holdout stays closed until the end)")
        if got["unverifiable"]:
            print(f"\n{len(got['unverifiable'])} question(s) dropped — gold "
                  f"passage not in the store:")
            for q in got["unverifiable"][:5]:
                print(f"  {q['question'][:70]}…  missing {q['missing']}")
        print(f"\n→ {OUT}")
        return

    if args.show:
        data = json.loads(OUT.read_text())
        for q in data["dev"]:
            if q["class"].startswith(args.show) or q["id"].startswith(args.show):
                print(f"\n[{q['id']}] ({q['origin']}) {q['question']}")
                for e in q["evidence"]:
                    print(f"   gold: {e}")


if __name__ == "__main__":
    main()

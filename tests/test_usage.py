"""
The library used the way someone who has not read it would use it.

Every other test here, and every bench, sets ``mem.bounds`` by hand. That is
reasonable in a bench — to compare retrieval units you have to hold the
boundaries fixed — but it meant nothing ever ran the path a new user gets, and
that path was broken for two days: a conversation crossing the budget silently
dropped everything except its last few turns, because no boundaries had been
supplied and the single unit spanning the whole history was disqualified from
its own candidate list.

Nothing below touches ``bounds``, ``_units`` or any underscore at all.
Construct, talk, ask. If it needs to know how the memory works to pass, it is
the wrong test.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart import Memory

# Each subject gets its own vocabulary and each turn its own sentence. An
# earlier version repeated one sentence per subject, which made every unit look
# alike: idf collapsed, BM25 stopped discriminating, and a test failed for the
# corpus rather than for the memory. Synthetic data has to be varied where the
# thing under test is a discriminator. Queries reuse words that appear verbatim
# in the corpus, because retrieval is lexical by design — and note the stemmer
# is English-only: on inflected languages a query form does not reach a turn
# with another form of the same word.
TOPICS = {
    "pricing": [
        "We settled on 55 euro a month for the subscription.",
        "Annual billing comes with a twenty percent discount.",
        "The trial period is fourteen days, no card required.",
        "Teams of ten seats or more get a separate tier.",
        "Refunds within a month, no questions asked.",
        "Invoices go out monthly, denominated in euro.",
        "Price increases are announced a quarter ahead.",
        "Students get forty percent off with proof of enrolment.",
    ],
    "deploy": [
        "We ship blue-green; rollback takes about a minute.",
        "Database migrations run as a separate step before rollout.",
        "Cache warmup happens on the green side in advance.",
        "The health check probes five endpoints in sequence.",
        "The load balancer is switched by hand after verification.",
        "The old side stays up for a day in case of rollback.",
        "Rollout logs are collected into their own index.",
        "Night deploys are forbidden; working hours only.",
    ],
    "hiring": [
        "We are looking for a second backend engineer, band up to two hundred.",
        "Interviews run two rounds plus a take-home task.",
        "The take-home is paid; the deadline is a week.",
        "Round one covers algorithms and SQL.",
        "Round two walks through a past project's architecture.",
        "Offers stay open for ten days.",
        "Probation is three months with regular feedback.",
        "No relocation package; the team is remote.",
    ],
    "vacation": [
        "I am off to Lisbon for two weeks in August.",
        "I will be reachable in the mornings until noon.",
        "Flights are not booked yet; waiting for a sale.",
        "Found a flat in Alfama, right by the tram.",
        "Taking the laptop but not planning to work.",
        "Nikita covers for me; handover is done.",
        "Roaming will be on, same phone number.",
        "Back on the thirty-first, at my desk on the second.",
    ],
}


def talk(mem, topic, turns=8, tag=""):
    """A stretch of conversation on one subject, no two turns alike."""
    lines = TOPICS[topic]
    for i in range(turns):
        line = lines[i % len(lines)]
        mem.append("user", f"{line} {tag}{i}")
        mem.append("assistant", f"Noted: {line} Will follow up {tag}{i}.")


def test_a_short_conversation_is_sent_whole():
    mem = Memory(budget=20_000)
    talk(mem, "pricing", turns=3)
    r = mem.compose("how much is the subscription?")
    assert r["mode"] == "passthrough"
    assert "55 euro" in " ".join(p["text"] for m in r["messages"] for p in m["parts"])


def test_a_long_conversation_still_reaches_its_beginning():
    """
    The one that would have failed all day.

    Talk about pricing, then at length about everything else until the budget
    is well past, then ask about pricing. The answer was said hundreds of
    turns ago and has to come back.
    """
    mem = Memory(budget=3_000)
    talk(mem, "pricing", turns=6, tag="early")
    for topic in ("deploy", "hiring", "vacation", "deploy", "hiring"):
        talk(mem, topic, turns=10)

    r = mem.compose("euro subscription month")
    assert r["mode"] == "assembled", "the conversation should have outgrown the budget"
    text = " ".join(p["text"] for m in r["messages"] for p in m["parts"])
    assert "55 euro" in text, "the start of the conversation became unreachable"


def test_boundaries_appear_without_anyone_asking():
    """Grouping is free and automatic; nobody has to call a segmenter."""
    mem = Memory(budget=3_000)
    talk(mem, "deploy", turns=20)
    assert len(mem.bounds) > 1
    assert mem.stats["segment_calls"] == 0, "no model may be called"


def test_recent_turns_stay_while_the_subject_holds():
    """
    No reserved slot, and none needed: while the subject holds, the newest
    turns are the subject and win on relevance like anything else.
    """
    mem = Memory(budget=3_000)
    talk(mem, "pricing", turns=6)
    for topic in ("deploy", "hiring", "vacation"):
        talk(mem, topic, turns=12)
    mem.append("user", "Back to the vacation: should I book the flights now?")

    r = mem.compose("Lisbon flights August")
    assert r["mode"] == "assembled"
    text = " ".join(p["text"] for m in r["messages"] for p in m["parts"])
    assert "Lisbon" in text
    assert "book the flights" in text, "the latest on-topic turn must arrive"


def test_the_selection_holds_still_across_turns_on_one_subject():
    """Rule 3 from the outside: same subject, no rebuild, so the cache holds."""
    mem = Memory(budget=3_000)
    for topic in ("pricing", "deploy", "hiring", "vacation"):
        talk(mem, topic, turns=16)

    first = mem.compose("rollback migrations balancer")
    assert first["mode"] == "assembled"
    rebuilds = mem.stats["reselects"]
    for _ in range(5):
        mem.append("user", "And if the rollback itself fails, then what?")
        mem.append("assistant", "We redeploy the previous image; migrations are reversible.")
        mem.compose("rollback migrations balancer")
    # The rule's promise is that rebuilds scale with subject changes, not with
    # turns — not that they never happen. The open stretch grows as the
    # subject continues, and once it displaces a settled unit from the budget
    # the selection legitimately shifts; measured live, that is one or two
    # rebuilds over thirty turns. Five same-subject turns may earn at most one.
    assert mem.stats["reselects"] - rebuilds <= 1, \
        "the selection is being rebuilt turn after turn on one subject"


def test_changing_the_subject_rebuilds_once():
    mem = Memory(budget=3_000)
    for topic in ("pricing", "deploy", "hiring", "vacation"):
        talk(mem, topic, turns=16)
    r = mem.compose("rollback migrations balancer")
    # An assembled view is the precondition, not an incidental: below the
    # budget nothing is selected and nothing can be rebuilt, so a test that
    # slipped into passthrough would pass by measuring nothing.
    assert r["mode"] == "assembled"
    before = mem.stats["reselects"]
    mem.compose("euro subscription discount tier")
    assert mem.stats["reselects"] == before + 1


def test_what_is_sent_stays_near_the_budget():
    mem = Memory(budget=3_000)
    for topic in ("pricing", "deploy", "hiring", "vacation"):
        talk(mem, topic, turns=16)
    r = mem.compose("euro subscription discount")
    assert r["mode"] == "assembled"
    assert r["chars"] <= 3_000 * 4.0, "past the overshoot ceiling"
    assert r["chars"] > 1_000, "suspiciously little was sent"


def test_the_query_is_always_last():
    mem = Memory(budget=3_000)
    for topic in ("pricing", "deploy"):
        talk(mem, topic, turns=16)
    q = "so, once more: how many euro for the subscription?"
    r = mem.compose(q)
    assert r["messages"][-1]["parts"][0]["text"] == q


def test_the_array_is_always_sendable():
    """
    The shape a provider will accept: no two assistant turns in a row, and
    never an assistant turn first.

    Real conversations break both — a person says two things before anyone
    answers, and plenty of them open with a greeting from the assistant. The
    smoke run caught this against a live API after thirty-four unit tests and
    two days of benches had not: nothing sent a composed array anywhere.
    """
    for budget in (600, 3_000, 500_000):
        m = Memory(budget=budget)
        m.append("assistant", "Hello! How can I help today?")
        for i in range(40):
            talk(m, "deploy", turns=1, tag=f"{i}-")
            m.append("assistant", "One more note about the rollback.")
            m.append("assistant", "And a second one; nobody interrupted.")
        roles = [msg["role"] for msg in m.compose("rollback migrations")["messages"]]
        assert roles[0] != "assistant", f"budget {budget}: array opens with the assistant"
        doubles = [i for i in range(1, len(roles))
                   if roles[i] == roles[i - 1] == "assistant"]
        assert not doubles, f"budget {budget}: consecutive assistant turns at {doubles}"


def test_stable_prefix_never_holds_the_moving_part():
    """
    ``stable_upto`` has to index a message, and everything after it has to be
    the part that changes. Merging turns makes the message count differ from
    the turn count, and an index into the wrong one silently points the cache
    breakpoint at the wrong place — or past the end.
    """
    for budget in (3_000, 500_000):
        m = Memory(budget=budget)
        for topic in ("pricing", "deploy", "hiring", "vacation"):
            talk(m, topic, turns=16)
        r = m.compose("euro subscription discount")
        assert 0 <= r["stable_upto"] < len(r["messages"]) - 1
        assert r["messages"][-1]["parts"][0]["text"] == "euro subscription discount"

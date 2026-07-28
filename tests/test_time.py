"""
Tests for relative-date resolution.

The failure being fixed was silent: the model received a turn saying "last
Saturday", a header giving the day it was said, and answered with a date six
weeks off. Nothing errored. So the tests that matter here are the ones about
not making that kind of mistake in the other direction — resolving to a wrong
date, or resolving something that was not a date at all — because those would
also be silent, and would be worse than leaving the phrase alone.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yait_byheart._time import parse_when, resolve
from yait_byheart.memory import Memory

THU = "1:51 pm on 25 May, 2023"          # a Thursday


def test_parses_the_formats_the_corpora_use():
    assert parse_when("1:56 pm on 8 May, 2023") == date(2023, 5, 8)
    assert parse_when("8 May, 2023") == date(2023, 5, 8)
    assert parse_when("May 8, 2023") == date(2023, 5, 8)
    assert parse_when("2023-05-08") == date(2023, 5, 8)


def test_unreadable_anchor_resolves_nothing():
    """Silence beats a confident wrong date."""
    assert parse_when("sometime last spring") is None
    assert resolve("I went yesterday", "sometime last spring") == "I went yesterday"
    assert resolve("I went yesterday", "") == "I went yesterday"


def test_yesterday_and_friends():
    assert resolve("we did it yesterday", THU).endswith("[24 May 2023]")
    assert resolve("we did it last night", THU).endswith("[24 May 2023]")
    assert resolve("we go tomorrow", THU).endswith("[26 May 2023]")
    assert resolve("we did it today", THU).endswith("[25 May 2023]")


def test_last_weekday_is_the_previous_one():
    # said on Thursday, so last Saturday is five days back
    assert resolve("I ran a race last Saturday", THU) == \
        "I ran a race last Saturday [20 May 2023]"
    # said on a Thursday, "last Thursday" is a full week back and not today
    assert resolve("last Thursday", THU) == "last Thursday [18 May 2023]"


def test_counted_offsets():
    assert resolve("three days ago", THU).endswith("[22 May 2023]")
    assert resolve("2 weeks ago", THU).endswith("[11 May 2023]")
    assert resolve("last week", THU).endswith("[18 May 2023]")
    assert resolve("last month", THU).endswith("[25 April 2023]")
    assert resolve("last year", THU).endswith("[25 May 2022]")


def test_longer_phrase_wins_over_shorter():
    out = resolve("the day before yesterday", THU)
    assert out == "the day before yesterday [23 May 2023]"
    assert out.count("[") == 1, "yesterday matched inside the longer phrase"


def test_several_in_one_turn_all_resolve():
    out = resolve("I went yesterday and I go again tomorrow", THU)
    assert "[24 May 2023]" in out and "[26 May 2023]" in out


def test_does_not_fire_on_words_that_merely_contain_last():
    for text in ("at last we finished", "the last piece", "lasting damage"):
        assert resolve(text, THU) == text


def test_month_end_clamps_instead_of_raising():
    # 31 March minus one month has no 31st to land on
    assert resolve("last month", "31 March, 2023").endswith("[28 February 2023]")


def test_original_text_is_never_modified():
    """The stored turn stays as spoken; annotation is a view."""
    m = Memory(budget=200, stability=0)
    m.append("user", "I ran a race last Saturday", when=THU)
    assert m.turns[0]["text"] == "I ran a race last Saturday"
    assert m.turns[0]["shown"] == "I ran a race last Saturday [20 May 2023]"


def test_resolved_dates_reach_the_composed_prompt():
    """The query has to share words with the turns, or nothing is selected."""
    m = Memory(budget=900, stability=0)
    for i in range(30):
        m.append("user" if i % 2 == 0 else "assistant",
                 f"turn {i}: we did it yesterday, plenty of filler text here",
                 when=THU)
    r = m.compose("what did we do yesterday")
    assert r["mode"] == "assembled"
    text = " ".join(p["text"] for msg in r["messages"] for p in msg["parts"])
    assert "[24 May 2023]" in text

"""
Resolving "last Saturday" into a date.

A conversation states time relative to the moment of speaking and almost never
absolutely. Retrieval hands the model the turn and the day it was said on, and
the model is then expected to do calendar arithmetic — for every such question,
every time it is asked. It is bad at it. Measured on LoCoMo: temporal questions
retrieved their evidence 84 % of the time and were answered correctly 69 %, and
of the failures inspected, every one had the evidence present and the date
wrong:

    evidence   "I ran a charity race for mental health last Saturday"
    gold       the Sunday before 25 May 2023
    answered   1 July 2023

The same failure appears in multi-hop questions that hinge on a date, so this
is not one category's problem.

Two decisions worth stating, because both could have gone the other way.

**Annotation, not substitution.** The original wording stays and the resolved
date is added beside it. Selecting text verbatim and losing nothing is the
property this memory is built on — the argument against extracting facts is
that extraction discards — and rewriting "last Saturday" to a date would be
extraction by another name, performed silently and irreversibly at ingest.

**Arithmetic, not a model.** Every expression here is a fixed pattern over a
known date. Sending it to a model would cost a call per turn, make ingest
non-deterministic, and answer a question that has one correct answer. What
cannot be resolved this way is left exactly as it was: the fallback is silence,
never a guess, because a confidently wrong date is worse than an unresolved
phrase the model can at least see is relative.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = {m: i + 1 for i, m in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})

WEEKDAYS = {d: i for i, d in enumerate(
    ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
     "sunday"))}

_DAY_MONTH_YEAR = re.compile(
    r"\b(\d{1,2})\s+([a-z]+),?\s+(\d{4})", re.I)          # 8 May, 2023
_MONTH_DAY_YEAR = re.compile(
    r"\b([a-z]+)\s+(\d{1,2}),?\s+(\d{4})", re.I)          # May 8, 2023
_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")         # 2023-05-08


def parse_when(when: str) -> "date | None":
    """
    Read the day a turn was said on, whatever shape it arrives in.

    Returns ``None`` rather than a default when nothing parses. A wrong anchor
    date would resolve every phrase in the turn wrongly and look authoritative
    doing it.
    """
    if not when:
        return None
    s = str(when)
    m = _ISO.search(s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DAY_MONTH_YEAR.search(s)
    if m and m.group(2).lower() in MONTHS:
        return date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = _MONTH_DAY_YEAR.search(s)
    if m and m.group(1).lower() in MONTHS:
        return date(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
    return None


def _shift_months(d: date, n: int) -> date:
    """Move by whole months, clamping a day that the target month lacks."""
    y, m = divmod((d.year * 12 + d.month - 1) - n, 12)
    m += 1
    for day in range(d.day, 27, -1):
        try:
            return date(y, m, day)
        except ValueError:
            continue
    return date(y, m, min(d.day, 28))


def _last_weekday(d: date, target: int) -> date:
    """
    The most recent past occurrence of a weekday.

    "last Saturday" said on a Saturday means the one before, not today, so a
    delta of zero becomes a full week.
    """
    delta = (d.weekday() - target) % 7
    return d - timedelta(days=delta or 7)


def _fmt(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


# Order matters: longer phrases first, so "the day before yesterday" is not
# consumed by "yesterday".
def _rules(anchor: date):
    wd = "|".join(WEEKDAYS)
    return (
        (re.compile(r"\bthe day before yesterday\b", re.I),
         lambda m: anchor - timedelta(days=2)),
        (re.compile(r"\bday before yesterday\b", re.I),
         lambda m: anchor - timedelta(days=2)),
        (re.compile(r"\byesterday\b", re.I),
         lambda m: anchor - timedelta(days=1)),
        (re.compile(r"\blast night\b", re.I),
         lambda m: anchor - timedelta(days=1)),
        (re.compile(r"\btomorrow\b", re.I),
         lambda m: anchor + timedelta(days=1)),
        (re.compile(r"\b(?:today|tonight|this morning|this afternoon|"
                    r"this evening)\b", re.I), lambda m: anchor),
        (re.compile(rf"\blast\s+({wd})\b", re.I),
         lambda m: _last_weekday(anchor, WEEKDAYS[m.group(1).lower()])),
        (re.compile(rf"\bthis past\s+({wd})\b", re.I),
         lambda m: _last_weekday(anchor, WEEKDAYS[m.group(1).lower()])),
        (re.compile(r"\b(?:a|last)\s+week\s+ago\b", re.I),
         lambda m: anchor - timedelta(days=7)),
        (re.compile(r"\blast\s+week\b", re.I),
         lambda m: anchor - timedelta(days=7)),
        (re.compile(r"\blast\s+month\b", re.I),
         lambda m: _shift_months(anchor, 1)),
        (re.compile(r"\blast\s+year\b", re.I),
         lambda m: date(anchor.year - 1, anchor.month, anchor.day)),
        (re.compile(r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|"
                    r"eight|nine|ten)\s+days?\s+ago\b", re.I),
         lambda m: anchor - timedelta(days=_count(m.group(1)))),
        (re.compile(r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|"
                    r"eight|nine|ten)\s+weeks?\s+ago\b", re.I),
         lambda m: anchor - timedelta(days=7 * _count(m.group(1)))),
        (re.compile(r"\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|"
                    r"eight|nine|ten)\s+months?\s+ago\b", re.I),
         lambda m: _shift_months(anchor, _count(m.group(1)))),
    )


_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
          "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _count(token: str) -> int:
    t = token.lower()
    return int(t) if t.isdigit() else _WORDS.get(t, 1)


def resolve(text: str, when: str) -> str:
    """
    Return *text* with every resolvable relative date annotated beside it.

        >>> resolve("I ran a race last Saturday", "1:51 pm on 25 May, 2023")
        'I ran a race last Saturday [20 May 2023]'

    Unchanged when the anchor cannot be read or nothing matches, so a caller
    can store the result unconditionally.
    """
    anchor = parse_when(when)
    if anchor is None or not text:
        return text

    # Collect matches first and rewrite once, right to left. Annotating in
    # place while scanning would shift every later offset, and a later rule
    # could match inside an annotation it just inserted.
    hits: list = []
    taken: list = []
    for pattern, to_date in _rules(anchor):
        for m in pattern.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue           # already covered by a longer phrase
            try:
                hits.append((m.start(), m.end(), to_date(m)))
                taken.append((m.start(), m.end()))
            except (ValueError, KeyError):
                continue

    out = text
    for start, end, d in sorted(hits, reverse=True):
        out = f"{out[:end]} [{_fmt(d)}]{out[end:]}"
    return out

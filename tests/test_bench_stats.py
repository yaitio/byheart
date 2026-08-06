"""
The bench's own arithmetic, checked.

``paired`` and ``controls`` decide whether a difference gets believed, so a
mistake in them does not produce an error — it produces a conclusion. Both are
small enough that every case here has a hand-computed answer:

    8 disagreements, all one way   p = 2 · C(8,0)/2⁸ = 2/256 = 0.0078125
    3 disagreements, all one way   p = 2 · C(3,0)/2³ = 2/8   = 0.25
    5 against 5                    p = 1
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from bench import Aborted, controls, paired


# ── paired ───────────────────────────────────────────────────────────────────

def test_agreement_is_discarded_and_disagreement_is_tested():
    a = {f"q{i}": True for i in range(18)}
    b = {f"q{i}": i < 10 for i in range(18)}      # b loses the last eight
    got = paired(a, b, quiet=True)
    assert (got["only_A"], got["only_B"], got["tied"]) == (8, 0, 10)
    assert got["discordant"] == 8
    assert got["p"] == pytest.approx(0.0078125)
    assert got["enough"]


def test_an_even_split_is_no_evidence():
    a = {f"q{i}": i < 5 for i in range(10)}
    b = {f"q{i}": i >= 5 for i in range(10)}
    got = paired(a, b, quiet=True)
    assert (got["only_A"], got["only_B"]) == (5, 5)
    assert got["p"] == pytest.approx(1.0)


def test_too_few_disagreements_is_said_out_loud():
    # p is 0.25 here, but the point is that three pairs cannot carry a claim
    # whatever p says — a small p off a handful of pairs reads as a finding.
    a = {f"q{i}": True for i in range(12)}
    b = {f"q{i}": i < 9 for i in range(12)}
    got = paired(a, b, quiet=True)
    assert got["discordant"] == 3
    assert got["p"] == pytest.approx(0.25)
    assert not got["enough"]


def test_perfect_agreement_is_not_a_result():
    a = b = {f"q{i}": i % 2 == 0 for i in range(10)}
    got = paired(a, b, quiet=True)
    assert got["discordant"] == 0
    assert got["p"] == pytest.approx(1.0)
    assert not got["enough"]


def test_only_questions_both_arms_answered_are_used():
    a = {"q1": True, "q2": True, "q3": True}
    b = {"q1": False}
    got = paired(a, b, quiet=True)
    assert got["shared"] == 1
    assert got["discordant"] == 1


def test_repeated_trials_compare_by_rate():
    # A question asked three times is a rate, not a verdict: two of three
    # beats one of three, and neither is simply "passed".
    a = {"q1": [True, True, False]}
    b = {"q1": [True, False, False]}
    got = paired(a, b, quiet=True)
    assert (got["only_A"], got["only_B"], got["tied"]) == (1, 0, 0)


def test_a_tie_on_rates_counts_as_a_tie():
    a = {"q1": [True, False]}
    b = {"q1": [False, True]}
    assert paired(a, b, quiet=True)["tied"] == 1


def test_no_shared_question_refuses_rather_than_returning_nothing():
    with pytest.raises(Aborted):
        paired({"q1": True}, {"q2": True}, quiet=True)


def test_names_reach_the_result_keys():
    got = paired({"q1": True}, {"q1": False}, names=("rag", "graph"), quiet=True)
    assert got["only_rag"] == 1 and got["only_graph"] == 0


# ── controls ─────────────────────────────────────────────────────────────────

def test_a_sound_instrument_reads():
    assert controls([True] * 20, [False] * 20)


def test_an_oracle_below_the_floor_condemns_the_metric():
    # Feeding the harness the answer and getting 75 % means the scorer is
    # missing correct answers, and every arm is then ranked by which ones it
    # happens to dislike.
    assert not controls([True] * 15 + [False] * 5, [False] * 20)


def test_noise_scoring_above_the_ceiling_condemns_it_too():
    assert not controls([True] * 20, [False] * 16 + [True] * 4)


def test_both_arms_are_required():
    with pytest.raises(Aborted):
        controls([], [False] * 10)
    with pytest.raises(Aborted):
        controls([True] * 10, [])

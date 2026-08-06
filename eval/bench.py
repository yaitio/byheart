"""
The parts every bench needs so that a run either produces a result or says why
it did not.

Written after a day in which roughly 1 800 model calls produced nothing. None
of the losses were statistical; all of them were operational, and each one has
a rule here:

    1 400 verdicts held in memory and printed at the end, killed mid-run
        → Trace: every result reaches disk before the next one starts

    206 calls made after the account ran out of credit, all failing
        → preflight before spending, and abort after N consecutive failures

    "0 failures in 30 probes" printed when every call had errored
        → a run with nothing in it raises instead of reporting

    160 results lost to rate limits because two benches ran at once
        → a lock, so the second one waits or says so

    a projection from cells of n=3 and n=25, wrong by seven points
        → report refuses to weight a cell below a floor

The intent is not ceremony. Each of these costs one line at the call site and
turns a silent waste into a message that names the cause.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path

LOCK = Path(os.environ.get("BENCH_LOCK", "/tmp/yait_bench.lock"))
MIN_CELL = int(os.environ.get("MIN_CELL", 30))
MAX_LOSS = float(os.environ.get("MAX_LOSS", 0.02))
STREAK = int(os.environ.get("STREAK", 10))

# input-token price per million, for the estimate only
RATES = {"claude-haiku-4-5": 1.0, "claude-sonnet-4-6": 3.0,
         "gpt-4o-mini": 0.15, "gpt-4o": 2.5, "deepseek-chat": 0.28,
         "qwen-plus": 0.4}


class Aborted(SystemExit):
    """Stopped on purpose, with a reason worth reading."""


# ── before spending ──────────────────────────────────────────────────────────

def preflight(*models) -> None:
    """
    Send one trivial call to each model before the batch starts.

    Two calls, against the several hundred that a dead key would otherwise
    consume one retry at a time. The curve run made 206 of those and its whole
    output was a file of identical error strings.
    """
    from adapters import aichain
    msg = [{"role": "user", "parts": [{"type": "text", "text": "reply: ok"}]}]
    for name in models:
        try:
            aichain(name)(msg)
        except Exception as exc:
            raise Aborted(f"preflight failed: {name} → "
                          f"{type(exc).__name__}: {str(exc)[:160]}\n"
                          f"run not started, nothing spent")
    print(f"preflight ok: {', '.join(models)}", flush=True)


def estimate(*legs, cap: float = 5.0) -> float:
    """
    Print what the run is about to cost and stop if it is more than expected.

    Each leg is ``(model, calls, tokens_per_call)``. Per leg rather than one
    figure for the run, because a scoring bench sends the whole context to the
    answering model and a few hundred tokens to the judge, and charging both at
    the context size overstates the bill by more than double — an estimate that
    cries wolf gets its cap raised out of habit, which is the one way this
    guard can fail.

    ``cap`` catches a typo in a coverage or budget variable: cheap to make,
    expensive to find afterwards.
    """
    total = 0.0
    print("estimated cost:", flush=True)
    for model, calls, tokens in legs:
        cost = calls * tokens / 1e6 * RATES.get(model, 1.0)
        total += cost
        print(f"  {model:<20} {calls:>6,} x ~{tokens:>6,} tokens  ${cost:>6.2f}")
    print(f"  {'total':<20} {'':>6} {'':>14}  ${total:>6.2f}", flush=True)
    if total > cap:
        raise Aborted(f"over the cap of ${cap:.2f}. Raise cap= deliberately "
                      f"or reduce coverage.")
    return total


class lock:
    """
    One bench at a time.

    Benches share a rate limit, so a second one running beside the first does
    not go twice as fast — it makes both fail. That is how 160 results were
    lost while the J-score run held the quota.
    """

    def __enter__(self):
        if LOCK.exists():
            age = time.time() - LOCK.stat().st_mtime
            if age < 3600:
                raise Aborted(
                    f"another bench is already running ({LOCK}, started "
                    f"{age/60:.0f} min ago). Wait, or delete the file "
                    f"if that process is dead.")
            LOCK.unlink()
        LOCK.write_text(str(os.getpid()))
        return self

    def __exit__(self, *exc):
        LOCK.unlink(missing_ok=True)
        return False


# ── while spending ───────────────────────────────────────────────────────────

class Trace:
    """
    Append-only record, flushed per row.

    A long run is not one event. Holding its results until the end means an
    interruption at ninety per cent is worth the same as an interruption at
    zero, which is what happened at 1400 of 3072.
    """

    def __init__(self, path, append: bool = False) -> None:
        self.path = Path(path)
        # Appending is for a run continuing an earlier one: truncating would
        # throw away exactly the results the continuation exists to keep.
        self.f = self.path.open("a" if append else "w")
        self.n = self.lost = 0
        self.streak = 0

    def add(self, row: dict, ok: bool = True) -> None:
        self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.f.flush()
        self.n += 1
        if ok:
            self.streak = 0
        else:
            self.lost += 1
            self.streak += 1
            if self.streak >= STREAK:
                raise Aborted(
                    f"\n{self.streak} consecutive failures — that is not a result, it is a "
                    f"breakage. Run stopped at {self.n} of the planned calls.\n"
                    f"What was scored so far: {self.path}")

    def close(self) -> None:
        self.f.close()


# ── after spending ───────────────────────────────────────────────────────────

def report(cells: dict, weights: dict | None = None, claim: float | None = None,
           lost: int = 0) -> "float | None":
    """
    Print per-cell rates, and a total only when the cells can carry one.

    ``cells`` maps a name to a list of booleans. A cell thinner than
    ``MIN_CELL`` is shown but excluded from the weighted total and named as
    excluded: the seven-point error in this project's one published projection
    came from weighting a cell of three and a cell of twenty-five, where the
    weighting was right and the rates underneath it were noise.
    """
    total_n = sum(len(v) for v in cells.values())
    if not total_n:
        raise Aborted("nothing to score: no verdicts at all")

    print(f"\n{'cell':<14} {'rate':>7} {'n':>6} {'±':>7}")
    thin = []
    for name in sorted(cells):
        v = cells[name]
        if not v:
            continue
        p = statistics.mean(v)
        se = math.sqrt(p * (1 - p) / len(v))
        mark = "  ← thin" if len(v) < MIN_CELL else ""
        if len(v) < MIN_CELL:
            thin.append(name)
        print(f"{name:<14} {p:>7.1%} {len(v):>6} {se*100:>6.1f}{mark}")

    flat = [x for v in cells.values() for x in v]
    p = statistics.mean(flat)
    se = math.sqrt(p * (1 - p) / len(flat))
    print(f"{'TOTAL':<14} {p:>7.1%} {len(flat):>6} {se*100:>6.1f}")
    print(f"  95 %: {(p-1.96*se)*100:.1f} .. {(p+1.96*se)*100:.1f}")

    if weights:
        usable = {k: v for k, v in cells.items()
                  if len(v) >= MIN_CELL and k in weights}
        if len(usable) < len(weights):
            missing = sorted(set(weights) - set(usable))
            print(f"  no reweighting: cells {missing} are thinner than "
                  f"{MIN_CELL}. A weighted estimate over noisy rates looks "
                  f"more precise than it is.")
        else:
            w = sum(weights[k] for k in usable)
            proj = sum(statistics.mean(usable[k]) * weights[k] for k in usable) / w
            print(f"  reweighted to the corpus mix: {proj:.1%}")

    if lost:
        share = lost / (len(flat) + lost)
        print(f"\nunscored: {lost} ({share:.1%})")
        if share > MAX_LOSS:
            print(f"  WARNING: more than {MAX_LOSS:.0%} — the numbers above are "
                  f"incomplete; not comparable with published numbers.")

    if claim is not None:
        d = (claim - p) / se if se else 0
        verdict = "inside the interval" if abs(d) < 1.96 else "OUTSIDE the interval"
        print(f"\ncompetitor's claim {claim:.1%}: {d:+.1f} sigma, {verdict}")
    return p


# ── comparing two arms ───────────────────────────────────────────────────────

def paired(a: dict, b: dict, names: "tuple[str, str]" = ("A", "B"),
           quiet: bool = False) -> dict:
    """
    Compare two arms on the questions they both answered.

    ``a`` and ``b`` map a question id to a verdict — a bool, or a list of
    bools when the question was asked several times. Only questions present in
    both are used, and only the ones where the two disagree carry any
    information about the difference: a question both got right says nothing
    about which is better, and counting it dilutes the ones that do.

    That dilution is not a rounding matter at the sizes this project runs.
    With thirty questions the standard error of a rate is about nine points,
    so an unpaired comparison cannot separate anything under roughly eighteen
    — which is larger than most effects worth shipping. Pairing throws away
    the agreement and tests the disagreement, where the whole signal is.

    ``p`` is an exact two-sided sign test. Below six discordant questions no
    honest test rejects anything at all, and ``enough`` says so rather than
    letting a small ``p`` off a handful of pairs look like a finding.
    """
    def rate(v) -> float:
        return statistics.mean([bool(x) for x in v]) if isinstance(v, (list, tuple)) \
            else float(bool(v))

    shared = sorted(set(a) & set(b))
    if not shared:
        raise Aborted("the two arms have no question in common — nothing to pair")

    wins_a = wins_b = tied = 0
    for q in shared:
        ra, rb = rate(a[q]), rate(b[q])
        if   ra > rb: wins_a += 1
        elif rb > ra: wins_b += 1
        else:         tied   += 1

    n = wins_a + wins_b
    # Exact binomial at p=0.5: the chance of a split this lopsided or worse.
    tail = sum(math.comb(n, i) for i in range(min(wins_a, wins_b) + 1)) / (2 ** n) \
        if n else 1.0
    p = min(1.0, 2 * tail)
    out = {"only_" + names[0]: wins_a, "only_" + names[1]: wins_b,
           "tied": tied, "discordant": n, "p": p, "enough": n >= 6,
           "shared": len(shared)}

    if not quiet:
        print(f"\npaired on {len(shared)} shared question(s)")
        print(f"  {names[0]} only: {wins_a}    {names[1]} only: {wins_b}    "
              f"both alike: {tied}")
        if not n:
            print("  the two never disagreed — no evidence either way")
        elif not out["enough"]:
            print(f"  {n} disagreement(s): too few to conclude anything, "
                  f"whatever p says (p={p:.3f})")
        else:
            verdict = "different" if p < 0.05 else "not distinguishable"
            print(f"  p={p:.4f} — {verdict}")
    return out


# ── checking the instrument ──────────────────────────────────────────────────

def controls(oracle: list, noise: list, floor: float = 0.95,
             ceiling: float = 0.05) -> bool:
    """
    Verify the measurement before believing anything measured with it.

    ``oracle`` is the harness run over material that contains the answer;
    ``noise`` the same harness over material that cannot. The first must score
    near everything and the second near nothing. If it does not, what is
    broken is the metric, and every comparison built on it is wrong in a
    direction that nothing in the output will reveal — a scorer that misses a
    correct answer one time in four makes every arm look equally mediocre, and
    the arms are then ranked by which of them the scorer happens to dislike.
    
    Half an hour of calls, and the only check here that can say the numbers
    themselves are worthless. Run it before the set, not after the surprise.
    """
    if not oracle or not noise:
        raise Aborted("controls need both arms: an oracle and a noise run")
    hi, lo = statistics.mean(oracle), statistics.mean(noise)
    ok = hi >= floor and lo <= ceiling

    print(f"\ncontrols   oracle {hi:.1%} (want ≥{floor:.0%}, n={len(oracle)})"
          f"   noise {lo:.1%} (want ≤{ceiling:.0%}, n={len(noise)})")
    if ok:
        print("  the instrument reads")
    else:
        print("  BROKEN: the metric is what is being measured here, not the "
              "system. Fix it before running the set — results taken with it "
              "are biased and nothing downstream will show it.")
    return ok

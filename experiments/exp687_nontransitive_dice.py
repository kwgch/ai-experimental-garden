#!/usr/bin/env python3
"""exp687 transfer K x B: Efron nontransitive dice.

Pairwise cycle win rates are all 2/3, yet mean order, median order and
four-way simultaneous-max shares all tell different stories.
Exact enumeration (36 pairs / 6^4 quadruples) + jitter robustness sim.
"""
import itertools
import math
import random
import statistics

DICE = {
    "A": [4, 4, 4, 4, 0, 0],
    "B": [3, 3, 3, 3, 3, 3],
    "C": [6, 6, 2, 2, 2, 2],
    "D": [5, 5, 5, 1, 1, 1],
}
NAMES = list(DICE)


def win_prob(x, y):
    """P(X>Y) + 0.5*P(X==Y) by exact enumeration over face pairs."""
    w = t = 0
    for a in x:
        for b in y:
            if a > b:
                w += 1
            elif a == b:
                t += 1
    return (w + 0.5 * t) / (len(x) * len(y))


def max_shares(dice=DICE):
    """Exact strict-max shares and tie rate for simultaneous roll."""
    names = list(dice)
    counts = {n: 0 for n in names}
    ties = total = 0
    for roll in itertools.product(*(dice[n] for n in names)):
        total += 1
        m = max(roll)
        winners = [names[i] for i, v in enumerate(roll) if v == m]
        if len(winners) == 1:
            counts[winners[0]] += 1
        else:
            ties += 1
    return {n: counts[n] / total for n in names}, ties / total


def jitter_cycle(width, reps=200000, seed=687):
    """Cycle win rates when each face gets fresh U(-width,width) noise
    per roll (noise redrawn each comparison)."""
    rng = random.Random(seed)
    pairs = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]
    wins = {p: 0.0 for p in pairs}
    for _ in range(reps):
        for p in pairs:
            x = rng.choice(DICE[p[0]]) + rng.uniform(-width, width)
            y = rng.choice(DICE[p[1]]) + rng.uniform(-width, width)
            wins[p] += 1.0 if x > y else 0.5 if x == y else 0.0
    return {p: wins[p] / reps for p in pairs}


def main():
    print("== summaries ==")
    for n in NAMES:
        d = DICE[n]
        print(f"{n} faces={d} mean={statistics.fmean(d):.4f} "
              f"median={statistics.median(d):.1f} sd={statistics.pstdev(d):.4f}")
    print("== pairwise win probs (row beats col) ==")
    for a in NAMES:
        print(a, " ".join(f"{win_prob(DICE[a], DICE[b]):.4f}" for b in NAMES))
    shares, tie = max_shares()
    print("== four-way strict max shares ==")
    for n in NAMES:
        print(f"{n} {shares[n]:.4f}")
    print(f"tie_rate={tie:.4f} sum={sum(shares.values()):.4f}")
    print("== mean-order agreement over 6 pairs ==")
    agree = disagree = tied = 0
    for a, b in itertools.combinations(NAMES, 2):
        ma, mb = statistics.fmean(DICE[a]), statistics.fmean(DICE[b])
        p = win_prob(DICE[a], DICE[b])
        if p == 0.5 or ma == mb:
            tied += 1
        elif (p > 0.5) == (ma > mb):
            agree += 1
        else:
            disagree += 1
        print(f"{a}-{b} P({a}>{b})={p:.4f} means {ma:.3f} vs {mb:.3f}")
    print(f"agree={agree} disagree={disagree} tied={tied}")
    for width in (0.4, 1.0):
        r = jitter_cycle(width)
        print(f"jitter U(-{width},{width}) cycle win rates:",
              " ".join(f"{a}>{b}={v:.4f}" for (a, b), v in r.items()),
              f"(SE~{math.sqrt(0.25/200000):.4f})")


if __name__ == "__main__":
    main()

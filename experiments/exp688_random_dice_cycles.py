#!/usr/bin/env python3
"""exp688 follow-up: how often are random dice triples nontransitive?

Faces iid uniform; sweep faces-per-die f and face-value set.
Hypothesis (motif D): cycle rate is 0 at f=1, peaks at small f, and
decays for large f because win-prob deviations linearize into a scalar
score ordering.
"""
import math
import random


def win_prob(x, y):
    w = t = 0
    for a in x:
        for b in y:
            if a > b:
                w += 1
            elif a == b:
                t += 1
    return (w + 0.5 * t) / (len(x) * len(y))


def is_cycle(dice):
    p01 = win_prob(dice[0], dice[1])
    p12 = win_prob(dice[1], dice[2])
    p20 = win_prob(dice[2], dice[0])
    return (p01 > 0.5 and p12 > 0.5 and p20 > 0.5) or \
           (p01 < 0.5 and p12 < 0.5 and p20 < 0.5)


def cycle_rate(f, face_fn, reps=20000, seed=688):
    rng = random.Random(seed + f)
    hits = 0
    for _ in range(reps):
        dice = [[face_fn(rng) for _ in range(f)] for _ in range(3)]
        hits += is_cycle(dice)
    p = hits / reps
    return p, math.sqrt(p * (1 - p) / reps)


def main():
    reps = 20000
    print(f"== faces iid uniform {{1..6}}, reps={reps} ==")
    for f in (1, 2, 3, 4, 6, 9, 12, 18, 24, 48):
        p, se = cycle_rate(f, lambda r: r.randint(1, 6), reps)
        print(f"f={f:2d} cycle_rate={p:.4f} SE={se:.4f}")
    print("== f=6, face set variants ==")
    for label, fn in [("{1,2}", lambda r: r.randint(1, 2)),
                      ("{1..3}", lambda r: r.randint(1, 3)),
                      ("{1..6}", lambda r: r.randint(1, 6)),
                      ("{1..20}", lambda r: r.randint(1, 20)),
                      ("U(0,1)", lambda r: r.random())]:
        p, se = cycle_rate(6, fn, reps, seed=700)
        print(f"faces={label:7s} cycle_rate={p:.4f} SE={se:.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exp064: Ehrenfest urn mixing -- cutoff or gradual? Lazy vs parity floor.

X = number of balls in urn A, X0 = 0, n balls total.
Non-lazy step: pick a ball uniformly and move it to the other urn:
  X -> X+1 w.p. (n-X)/n, X -> X-1 w.p. X/n.  Parity flips every step.
Lazy step: stay w.p. 1/2, else do the non-lazy move.
Stationary distribution is Bin(n, 1/2) for both.
Exact distribution by DP iteration; report TV distance to stationary,
mean and variance at checkpoints. Predictions 339-345.
"""
import math


def stationary(n):
    return [math.comb(n, k) / 2 ** n for k in range(n + 1)]


def step(dist, n, lazy):
    out = [0.0] * (n + 1)
    stay = 0.5 if lazy else 0.0
    move = 1.0 - stay
    for x, p in enumerate(dist):
        if p == 0.0:
            continue
        out[x] += stay * p
        if x < n:
            out[x + 1] += move * p * (n - x) / n
        if x > 0:
            out[x - 1] += move * p * x / n
    return out


def stats(dist, stat):
    tv = 0.5 * sum(abs(a - b) for a, b in zip(dist, stat))
    mean = sum(k * p for k, p in enumerate(dist))
    var = sum(p * (k - mean) ** 2 for k, p in enumerate(dist))
    return tv, mean, var


def run(n, lazy, checkpoints):
    stat = stationary(n)
    dist = [0.0] * (n + 1)
    dist[0] = 1.0
    results = {}
    t = 0
    for cp in sorted(checkpoints):
        while t < cp:
            dist = step(dist, n, lazy)
            t += 1
        results[cp] = stats(dist, stat)
    return results


def main():
    for n, lazy, cps in [
        (100, True, [58, 115, 172, 230, 345, 460]),
        (100, False, [115, 230, 460]),
        (400, True, [599, 1198, 2396]),
    ]:
        res = run(n, lazy, cps)
        for t in cps:
            tv, mean, var = res[t]
            print(f"n={n} lazy={lazy} t={t} TV={tv:.4f} mean={mean:.3f} "
                  f"var={var:.3f} var_ratio={var / (n / 4):.4f}")


if __name__ == "__main__":
    main()

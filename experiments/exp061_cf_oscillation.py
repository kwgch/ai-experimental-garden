#!/usr/bin/env python3
"""Exp061: oscillation decay of P(a_n=1) in continued fractions (Unc65)."""
import math
import random

GK1 = math.log2(4 / 3)  # 0.415037...


def partial_quotients(x, steps):
    out = []
    for _ in range(steps):
        if x <= 0:
            break
        inv = 1.0 / x
        a = int(inv)
        out.append(a)
        x = inv - a
    return out


def run(n_samples, steps, seed, invariant):
    rng = random.Random(seed)
    counts = [0] * steps
    for _ in range(n_samples):
        if invariant:
            # CDF F(x)=log2(1+x) -> x = 2^u - 1
            x = 2.0 ** rng.random() - 1.0
        else:
            x = rng.random()
        for i, a in enumerate(partial_quotients(x, steps)):
            if a == 1:
                counts[i] += 1
    return [c / n_samples for c in counts]


def main():
    steps = 8
    uni = run(1_000_000, steps, 6101, invariant=False)
    inv = run(1_000_000, steps, 6102, invariant=True)
    print("GK1", round(GK1, 6))
    print("uniform P(an=1)", [round(p, 6) for p in uni])
    print("uniform d_n", [round(p - GK1, 6) for p in uni])
    print("invariant P(an=1)", [round(p, 6) for p in inv])
    print("invariant d_n", [round(p - GK1, 6) for p in inv])
    d = [p - GK1 for p in uni]
    print("ratios d(n+1)/d(n)",
          [round(d[i + 1] / d[i], 4) for i in range(5)])
    print("se approx", round(math.sqrt(0.415 * 0.585 / 1_000_000), 6))


if __name__ == "__main__":
    main()

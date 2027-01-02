#!/usr/bin/env python3
"""exp840: happy density scaling 10^k (k=2..7), prime / multiple-of-9 rates,
base-3 density scaling. Follow-up to exp839."""
from exp839_happy_numbers import classify_small, F3, base_census


def density_and_maxsteps(n_max):
    happy, s1, _ = classify_small(600)
    n_happy, max_steps = 0, 0
    for n in range(1, n_max + 1):
        if n == 1:
            n_happy += 1
            continue
        s = F3[n // 1000 % 1000] + F3[n % 1000] + (n // 10**6) ** 2 \
            if n < 10**7 else 1  # n == 10^7 exactly
        if happy[s]:
            n_happy += 1
            st = 1 + s1[s]
            if st > max_steps:
                max_steps = st
    return n_happy / n_max, max_steps


def prime_and_mod9_rates(n_max=10**6):
    happy, _, _ = classify_small(600)
    sieve = bytearray(b"\x01") * (n_max + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(n_max ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * len(sieve[i * i::i])
    groups = {"prime": [0, 0], "composite": [0, 0], "mult9": [0, 0], "nonmult9": [0, 0]}
    for n in range(2, n_max + 1):
        is_h = happy[F3[n // 1000 % 1000] + F3[n % 1000] + (n // 10**6) ** 2]
        g = "prime" if sieve[n] else "composite"
        groups[g][1] += 1; groups[g][0] += is_h
        g = "mult9" if n % 9 == 0 else "nonmult9"
        groups[g][1] += 1; groups[g][0] += is_h
    return {g: h / t for g, (h, t) in groups.items()}


if __name__ == "__main__":
    prev = None
    for k in range(2, 8):
        d, ms = density_and_maxsteps(10**k)
        print(f"k={k} n<=1e{k} density={d:.6f} max_steps={ms}"
              + (f" delta={d - prev:+.6f}" if prev is not None else ""))
        prev = d
    r = prime_and_mod9_rates()
    print("rates:", {g: round(v, 6) for g, v in r.items()},
          f"prime/composite={r['prime']/r['composite']:.4f}",
          f"mult9/nonmult9={r['mult9']/r['nonmult9']:.4f}")
    for k in (8, 10, 12):
        b3 = base_census(3, 3**k)
        print(f"base3 n<=3^{k} density={b3['density']:.6f} attractors={b3['n_attractors']}")

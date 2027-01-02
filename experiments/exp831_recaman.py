#!/usr/bin/env python3
"""exp831: Recaman sequence, N=200000.

a(0)=0; a(n)=a(n-1)-n if positive and unseen, else a(n-1)+n.
Exact generation. Statistics on x=a(n)/n over the second half
(mean AND median), back-step fraction, distinct ratio, coverage
of [1,N], max, first duplicate.
Alternative mechanisms: (i) ignore-seen greedy (back iff a>n),
(ii) coin-flip walk with steps +-n (RMS vs n^1.5/sqrt(3)).
Robustness: start a(0)=1.
"""
import math
import random
import statistics

N = 200_000


def recaman(n_terms, a0=0):
    """Return (terms list a[0..n_terms], back_flags list for n>=1)."""
    a = a0
    seen = {a0}
    terms = [a0]
    backs = []
    for n in range(1, n_terms + 1):
        cand = a - n
        if cand > 0 and cand not in seen:
            a = cand
            backs.append(True)
        else:
            a = a + n
            backs.append(False)
        seen.add(a)
        terms.append(a)
    return terms, backs


def recaman_bruteforce(n_terms):
    """Independent implementation with list membership (for tests)."""
    terms = [0]
    for n in range(1, n_terms + 1):
        cand = terms[-1] - n
        if cand > 0 and cand not in terms:
            terms.append(cand)
        else:
            terms.append(terms[-1] + n)
    return terms


def ignore_seen(n_terms):
    a = 0
    terms = [0]
    backs = []
    for n in range(1, n_terms + 1):
        if a - n > 0:
            a -= n
            backs.append(True)
        else:
            a += n
            backs.append(False)
        terms.append(a)
    return terms, backs


def coin_walk_rms(n=2000, reps=2000, seed=831):
    rng = random.Random(seed)
    total = 0.0
    for _ in range(reps):
        a = 0
        for k in range(1, n + 1):
            a += k if rng.random() < 0.5 else -k
        total += a * a
    return math.sqrt(total / reps) / n ** 1.5


def summarize(n_terms=N, a0=0):
    terms, backs = recaman(n_terms, a0=a0)
    half = n_terms // 2
    xs = [terms[n] / n for n in range(half + 1, n_terms + 1)]
    seen = set(terms)
    coverage = sum(1 for v in range(1, n_terms + 1) if v in seen) / n_terms
    first_dup = None
    s = set()
    for n, v in enumerate(terms):
        if v in s:
            first_dup = (n, v)
            break
        s.add(v)
    # weighted identity: a(N) - a(0) = sum s_n n
    weighted = sum(((-n) if b else n) for n, b in enumerate(backs, start=1))
    return {
        "N": n_terms,
        "a0": a0,
        "mean_x": statistics.mean(xs),
        "median_x": statistics.median(xs),
        "mean_over_median": statistics.mean(xs) / statistics.median(xs),
        "p_x_gt2": sum(1 for x in xs if x > 2) / len(xs),
        "p_x_lt_half": sum(1 for x in xs if x < 0.5) / len(xs),
        "back_frac": sum(backs) / len(backs),
        "back_frac_second_half": sum(backs[half:]) / len(backs[half:]),
        "distinct_ratio": len(seen) / (n_terms + 1),
        "coverage_1_N": coverage,
        "max_a_over_N": max(terms) / n_terms,
        "max_x_second_half": max(xs),
        "first_dup": first_dup,
        "a_N": terms[-1],
        "weighted_identity_ok": weighted == terms[-1] - a0,
    }


def main():
    r = summarize()
    for k, v in r.items():
        print(k, v)
    alt_terms, alt_backs = ignore_seen(N)
    half = N // 2
    alt_xs = [alt_terms[n] / n for n in range(half + 1, N + 1)]
    print("alt_ignore_seen back_frac", sum(alt_backs) / len(alt_backs))
    print("alt_ignore_seen mean_x", statistics.mean(alt_xs))
    print("alt_ignore_seen median_x", statistics.median(alt_xs))
    print("alt_ignore_seen max_a_over_N", max(alt_terms) / N)
    print("coin_walk_rms_over_n15", coin_walk_rms())
    print("coin_walk_theory", 1 / math.sqrt(3))
    r1 = summarize(a0=1)
    print("a0_1 mean_x", r1["mean_x"], "median_x", r1["median_x"],
          "back_frac", r1["back_frac"], "distinct_ratio", r1["distinct_ratio"])
    print("mean_x_diff_a0", abs(r1["mean_x"] - r["mean_x"]))


if __name__ == "__main__":
    main()

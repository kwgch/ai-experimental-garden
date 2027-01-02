#!/usr/bin/env python3
"""exp829: reverse-and-add (palindrome / Lychrel candidates), n=1..10000.

Exact enumeration, cap 200 steps. Initial palindromes count as 0 steps.
Alternative mechanism: iid palindrome model with per-step palindrome
probability 10^-floor(d/2) at fixed digit length d.
Robustness: n=1..1000 subset.
"""
import statistics
from collections import Counter

CAP = 200


def rev_add(n):
    return n + int(str(n)[::-1])


def steps_to_palindrome(n, cap=CAP):
    """Steps to reach a palindrome, or None if not within cap."""
    x = n
    for t in range(cap + 1):
        s = str(x)
        if s == s[::-1]:
            return t
        x = x + int(s[::-1])
    return None


def steps_bruteforce(n, cap=CAP):
    """Independent arithmetic-reversal implementation (for tests)."""
    def rev(x):
        r = 0
        while x:
            r = r * 10 + x % 10
            x //= 10
        return r

    def is_pal(x):
        return x == rev(x)

    x = n
    for t in range(cap + 1):
        if is_pal(x):
            return t
        x = x + rev(x)
    return None


def summarize(N, cap=CAP):
    steps = {}
    unresolved = []
    for n in range(1, N + 1):
        t = steps_to_palindrome(n, cap)
        if t is None:
            unresolved.append(n)
        else:
            steps[n] = t
    vals = list(steps.values())
    nonpal = [n for n in range(1, N + 1) if str(n) != str(n)[::-1]]
    within4 = sum(1 for n in nonpal if steps.get(n, 10**9) <= 4)
    # iid alternative: fixed digits d, per-step p = 10^-floor(d/2)
    iid4 = 0.0
    for n in nonpal:
        d = len(str(n))
        p = 10.0 ** (-(d // 2))
        iid4 += 1 - (1 - p) ** 4
    iid4 /= len(nonpal)
    max_steps = max(vals)
    return {
        "N": N,
        "resolved_rate": len(steps) / N,
        "unresolved": len(unresolved),
        "unresolved_first": unresolved[:15],
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "mean_over_median": statistics.mean(vals) / statistics.median(vals),
        "within4_rate_nonpal": within4 / len(nonpal),
        "iid_within4": iid4,
        "ratio_vs_iid": (within4 / len(nonpal)) / iid4,
        "max_steps": max_steps,
        "argmax_first": min(n for n, t in steps.items() if t == max_steps),
        "dist": dict(sorted(Counter(vals).items())),
    }


def main():
    for N in (1000, 10000):
        s = summarize(N)
        print(f"N={N} resolved_rate={s['resolved_rate']:.4f} "
              f"unresolved={s['unresolved']} first={s['unresolved_first']}")
        print(f"  mean={s['mean']:.3f} median={s['median']} "
              f"mean/median={s['mean_over_median']:.3f}")
        print(f"  within4(nonpal)={s['within4_rate_nonpal']:.4f} "
              f"iid={s['iid_within4']:.4f} ratio={s['ratio_vs_iid']:.2f}")
        print(f"  max_steps={s['max_steps']} argmax_first={s['argmax_first']}")
        print(f"  dist={s['dist']}")


if __name__ == "__main__":
    main()

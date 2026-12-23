#!/usr/bin/env python3
"""Experiment 015: where does greedy fail on 3-coin systems {1, a, b}?

For every 1 < a < b <= 30 and amounts 1..200, compare the greedy coin
count (largest first) against the exact optimum (DP). Mechanism under
test: at amount (q+1)*a with q = b//a, r = b%a, greedy pays one b plus
(a-r) ones = a-r+1 coins, while q+1 a-coins suffice, so the excess
s = a-r-q > 0 guarantees a failure at that amount. Questions (theme 3,
mapping where a predictor/heuristic fails, new substrate):
  - what fraction of coin systems have any greedy failure?
  - median per-system failure rate over amounts, max excess coins?
  - does the mechanism score s rank-predict the failure rate (Spearman)?
Deterministic: no seed noise. Stability via odd/even-a split halves.
Note: amounts capped at 200; for 3-coin systems the smallest
counterexample (if any) is known to be below a+b <= 59 (Kozen-Zaks
style bound), so the cap should not hide failing systems.
"""
import json
import math

MAX_DENOM = 30
MAX_AMOUNT = 200


def greedy_count(amount, denoms):
    """Coins used by greedy (largest denomination first). denoms sorted."""
    count = 0
    rest = amount
    for d in reversed(denoms):
        count += rest // d
        rest %= d
    return count


def optimal_counts(max_amount, denoms):
    """DP table: optimal_counts[x] = min coins for amount x (0..max)."""
    inf = float("inf")
    dp = [0] + [inf] * max_amount
    for x in range(1, max_amount + 1):
        dp[x] = 1 + min(dp[x - d] for d in denoms if d <= x)
    return dp


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            out[order[k]] = mean_rank
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    sxx = sum((x - mx) ** 2 for x in rx)
    syy = sum((y - my) ** 2 for y in ry)
    return sxy / math.sqrt(sxx * syy)


def median(values):
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0


def system_stats(a, b, max_amount=MAX_AMOUNT):
    denoms = [1, a, b]
    dp = optimal_counts(max_amount, denoms)
    failures = 0
    max_excess = 0
    first_failure = None
    for amount in range(1, max_amount + 1):
        excess = greedy_count(amount, denoms) - dp[amount]
        if excess > 0:
            failures += 1
            if first_failure is None:
                first_failure = amount
            max_excess = max(max_excess, excess)
    q, r = divmod(b, a)
    return {
        "a": a, "b": b, "s": a - r - q,
        # Post-hoc correction (found by the invariant test before the main
        # run): when r == 0 the amount (q+1)*a is b+a and greedy uses
        # 2 coins, so the mechanism does not apply. s as predicted keeps
        # the original definition; s_corrected sends r == 0 below zero.
        "s_corrected": (a - r - q) if r > 0 else -q,
        "failure_rate": failures / max_amount,
        "max_excess": max_excess,
        "first_failure": first_failure,
    }


def analyze(max_denom=MAX_DENOM, max_amount=MAX_AMOUNT):
    systems = [system_stats(a, b, max_amount)
               for a in range(2, max_denom + 1)
               for b in range(a + 1, max_denom + 1)]
    rates = [s["failure_rate"] for s in systems]
    scores = [s["s"] for s in systems]
    failing = [s for s in systems if s["failure_rate"] > 0]
    worst = max(systems, key=lambda s: s["max_excess"])
    highest_rate = max(systems, key=lambda s: s["failure_rate"])

    def split_spearman(parity):
        sub = [s for s in systems if s["a"] % 2 == parity]
        return spearman([s["s"] for s in sub],
                        [s["failure_rate"] for s in sub])

    # Descriptive: failure rate by sign of the mechanism score.
    by_sign = {}
    for label, pred in (("s>0", lambda s: s > 0), ("s<=0", lambda s: s <= 0)):
        sub = [s for s in systems if pred(s["s"])]
        by_sign[label] = {
            "n": len(sub),
            "frac_any_failure": (sum(1 for s in sub if s["failure_rate"] > 0)
                                 / len(sub)) if sub else None,
            "median_failure_rate": median([s["failure_rate"] for s in sub])
            if sub else None,
        }
    return {
        "n_systems": len(systems),
        "max_amount": max_amount,
        "frac_any_failure": len(failing) / len(systems),
        "median_failure_rate": median(rates),
        "mean_failure_rate": sum(rates) / len(rates),
        "max_excess": worst["max_excess"],
        "max_excess_system": [1, worst["a"], worst["b"]],
        "highest_failure_rate": highest_rate["failure_rate"],
        "highest_failure_rate_system": [1, highest_rate["a"],
                                        highest_rate["b"]],
        "spearman_s_failure_rate": spearman(scores, rates),
        "spearman_s_corrected_failure_rate": spearman(
            [s["s_corrected"] for s in systems], rates),
        "spearman_odd_a": split_spearman(1),
        "spearman_even_a": split_spearman(0),
        "by_sign": by_sign,
        "max_first_failure": max((s["first_failure"] for s in failing),
                                 default=None),
    }


def main():
    print(json.dumps(analyze(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

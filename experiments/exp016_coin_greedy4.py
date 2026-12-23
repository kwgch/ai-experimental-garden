#!/usr/bin/env python3
"""Experiment 016: does the pairwise mechanism score classify greedy
failure on 4-coin systems {1, a, b, c}?

Follow-up to exp015 (3-coin systems), where failure was exactly
s = a - (b mod a) - floor(b/a) > 0 and r = b mod a > 0 (threshold-like,
not gradual). Uncertainty 22 asked whether the sign of a pairwise
mechanism score remains a classifier with 4 denominations, or whether
rescue by an intermediate coin (false positives) and three-way
interaction (false negatives) break it.

All 2 <= a < b < c <= 30 systems (3654), amounts 1..200, greedy vs exact
DP optimum. Classifier: some pair x < y in {a, b, c} has
s_xy = x - (y mod x) - floor(y/x) > 0 and y mod x > 0.
Also reports the adjacent-pairs-only variant. Deterministic: no seed
noise. Stability via c-parity split halves.
"""
import itertools
import json
import statistics

MAX_DENOM = 30
MAX_AMOUNT = 200


def greedy_count(amount, denoms):
    count = 0
    rest = amount
    for d in reversed(denoms):
        count += rest // d
        rest %= d
    return count


def optimal_counts(max_amount, denoms):
    inf = float("inf")
    dp = [0] + [inf] * max_amount
    for x in range(1, max_amount + 1):
        dp[x] = 1 + min(dp[x - d] for d in denoms if d <= x)
    return dp


def pair_score(x, y):
    q, r = divmod(y, x)
    return x - r - q, r


def classifier(denoms, adjacent_only=False):
    """True if some pair (x, y) has s > 0 and r > 0. denoms includes 1."""
    coins = denoms[1:]
    if adjacent_only:
        pairs = list(zip(coins, coins[1:]))
    else:
        pairs = list(itertools.combinations(coins, 2))
    return any(s > 0 and r > 0 for s, r in (pair_score(x, y) for x, y in pairs))


def max_pair_s(denoms):
    return max(pair_score(x, y)[0]
               for x, y in itertools.combinations(denoms[1:], 2))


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
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx)
           * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def analyze(max_denom=MAX_DENOM, max_amount=MAX_AMOUNT):
    rows = []
    for a, b, c in itertools.combinations(range(2, max_denom + 1), 3):
        denoms = [1, a, b, c]
        dp = optimal_counts(max_amount, denoms)
        fails = [x for x in range(1, max_amount + 1)
                 if greedy_count(x, denoms) > dp[x]]
        rows.append({
            "denoms": denoms,
            "any_failure": bool(fails),
            "failure_rate": len(fails) / max_amount,
            "max_excess": max((greedy_count(x, denoms) - dp[x]
                               for x in fails), default=0),
            "first_failure": fails[0] if fails else None,
            "pred": classifier(denoms),
            "pred_adjacent": classifier(denoms, adjacent_only=True),
            "max_s": max_pair_s(denoms),
        })
    n = len(rows)
    failing = [r for r in rows if r["any_failure"]]

    def rates(sub):
        m = len(sub)
        return {
            "n": m,
            "frac_any_failure": sum(r["any_failure"] for r in sub) / m,
            "classifier_match": sum(r["pred"] == r["any_failure"]
                                    for r in sub) / m,
            "adjacent_match": sum(r["pred_adjacent"] == r["any_failure"]
                                  for r in sub) / m,
            "fp_rate": sum(r["pred"] and not r["any_failure"]
                           for r in sub) / m,
            "fn_rate": sum(not r["pred"] and r["any_failure"]
                           for r in sub) / m,
        }

    out = rates(rows)
    out.update({
        "n_systems": n,
        "median_failure_rate_failing":
            statistics.median(r["failure_rate"] for r in failing),
        "median_failure_rate_all":
            statistics.median(r["failure_rate"] for r in rows),
        "max_excess": max(r["max_excess"] for r in rows),
        "spearman_max_s_failure_rate": spearman(
            [r["max_s"] for r in rows], [r["failure_rate"] for r in rows]),
        "fp_examples": [r["denoms"] for r in rows
                        if r["pred"] and not r["any_failure"]][:10],
        "fn_examples": [[r["denoms"], r["first_failure"]] for r in rows
                        if not r["pred"] and r["any_failure"]][:10],
        "split_c_even": rates([r for r in rows if r["denoms"][3] % 2 == 0]),
        "split_c_odd": rates([r for r in rows if r["denoms"][3] % 2 == 1]),
    })
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, ensure_ascii=False))

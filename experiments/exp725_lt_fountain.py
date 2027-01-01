#!/usr/bin/env python3
"""LT fountain codes: ideal vs robust soliton peeling (transfer J x D).

Motif J (boundary / small component): the ripple -- source symbols sitting
in degree-1 encoded symbols -- is the small component whose extinction
kills peeling (cf. exp561 LDPC peeling residual, exp411 xor-filter peeling
threshold). Ideal soliton keeps expected ripple = 1 (critical); robust
soliton fattens it to ~R = c ln(k/delta) sqrt(k).
Motif D (finite size): the overhead fraction needed should shrink with k.
Alternative mechanism: Poisson degree with the same mean as ideal soliton
but no replenishment structure.
"""
import bisect
import json
import math
import random
import statistics


def ideal_cdf(k):
    pmf = [0.0] * (k + 1)
    pmf[1] = 1.0 / k
    for d in range(2, k + 1):
        pmf[d] = 1.0 / (d * (d - 1))
    return _cdf(pmf)


def robust_cdf(k, c=0.1, delta=0.5):
    R = c * math.log(k / delta) * math.sqrt(k)
    pmf = [0.0] * (k + 1)
    pmf[1] = 1.0 / k
    for d in range(2, k + 1):
        pmf[d] = 1.0 / (d * (d - 1))
    dstar = int(k / R)
    for d in range(1, k + 1):
        if d < dstar:
            pmf[d] += R / (k * d)
        elif d == dstar:
            pmf[d] += R * math.log(R / delta) / k
    return _cdf(pmf)


def poisson_cdf(k, lam):
    pmf = [0.0] * (k + 1)
    p = math.exp(-lam)
    for d in range(1, k + 1):
        p *= lam / d
        pmf[d] = p
    return _cdf(pmf)  # conditioned on >=1 by renormalization in _cdf


def _cdf(pmf):
    total = sum(pmf)
    cdf, acc = [], 0.0
    for p in pmf:
        acc += p / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def mean_degree(cdf):
    return sum(d * (cdf[d] - cdf[d - 1]) for d in range(1, len(cdf)))


def one_trial(rng, k, m, cdf):
    """Peeling decode; returns dict with success/decoded/ripple stats."""
    var_to_checks = [[] for _ in range(k)]
    deg = [0] * m
    xorsum = [0] * m
    total_deg = 0
    for ci in range(m):
        d = bisect.bisect_left(cdf, rng.random())
        if d < 1:
            d = 1
        total_deg += d
        deg[ci] = d
        x = 0
        for v in rng.sample(range(k), d):
            var_to_checks[v].append(ci)
            x ^= v
        xorsum[ci] = x
    ripple = []
    in_ripple = [False] * k
    for ci in range(m):
        if deg[ci] == 1:
            v = xorsum[ci]
            if not in_ripple[v]:
                in_ripple[v] = True
                ripple.append(v)
    initial_ripple = len(ripple)
    decoded = [False] * k
    n_decoded = 0
    min_ripple = initial_ripple
    head = 0
    while head < len(ripple):
        min_ripple = min(min_ripple, len(ripple) - head)
        v = ripple[head]
        head += 1
        if decoded[v]:
            continue
        decoded[v] = True
        n_decoded += 1
        for ci in var_to_checks[v]:
            deg[ci] -= 1
            xorsum[ci] ^= v
            if deg[ci] == 1:
                u = xorsum[ci]
                if not decoded[u] and not in_ripple[u]:
                    in_ripple[u] = True
                    ripple.append(u)
    return {
        "success": n_decoded == k,
        "decoded_frac": n_decoded / k,
        "mean_degree": total_deg / m,
        "initial_ripple": initial_ripple,
        "min_ripple": min_ripple,
    }


def run_condition(name, k, eps, cdf, reps, seed):
    rng = random.Random(seed)
    m = int(round(k * (1 + eps)))
    rows = [one_trial(rng, k, m, cdf) for _ in range(reps)]
    succ = [r["success"] for r in rows]
    frac = [r["decoded_frac"] for r in rows]
    fail_frac = [r["decoded_frac"] for r in rows if not r["success"]]
    out = {
        "condition": name, "k": k, "eps": eps, "m": m, "reps": reps,
        "success_rate": sum(succ) / reps,
        "success_se": math.sqrt(max(sum(succ) / reps * (1 - sum(succ) / reps), 0) / reps),
        "decoded_mean": statistics.fmean(frac),
        "decoded_median": statistics.median(frac),
        "mean_degree": statistics.fmean(r["mean_degree"] for r in rows),
        "initial_ripple_mean": statistics.fmean(r["initial_ripple"] for r in rows),
        "initial_ripple_median": statistics.median(r["initial_ripple"] for r in rows),
        "min_ripple_median": statistics.median(r["min_ripple"] for r in rows),
        "fail_decoded_median": statistics.median(fail_frac) if fail_frac else None,
        "fail_decoded_mean": statistics.fmean(fail_frac) if fail_frac else None,
        "n_fail": len(fail_frac),
    }
    print(json.dumps(out), flush=True)
    return out


def main():
    k = 1000
    ideal = ideal_cdf(k)
    robust = robust_cdf(k)
    pois = poisson_cdf(k, mean_degree(ideal))
    print(json.dumps({"theory_mean_degree_ideal": mean_degree(ideal),
                      "theory_mean_degree_robust": mean_degree(robust)}), flush=True)
    run_condition("ideal_eps0", k, 0.0, ideal, 250, 72501)
    run_condition("ideal_eps0.2", k, 0.2, ideal, 250, 72502)
    run_condition("robust_eps0", k, 0.0, robust, 250, 72503)
    run_condition("robust_eps0.05", k, 0.05, robust, 250, 72504)
    run_condition("robust_eps0.10", k, 0.10, robust, 250, 72505)
    run_condition("poisson_eps0.05", k, 0.05, pois, 250, 72506)
    run_condition("robust_k100_eps0.05", 100, 0.05, robust_cdf(100), 400, 72507)
    run_condition("robust_k10000_eps0.05", 10000, 0.05, robust_cdf(10000), 60, 72508)


if __name__ == "__main__":
    main()

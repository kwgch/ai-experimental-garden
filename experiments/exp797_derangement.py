"""exp797 transfer LxG: derangement conditioning vs cycle count / longest cycle.

Exact parts:
- d_m = P(derangement of m) by inclusion-exclusion series.
- E[#cycles | derangement] = sum_{k>=2} d_{n-k} / (k d_n).
- Longest-cycle CDF by DP: cycle length of element 1 is uniform on 1..m,
  so g_K[m] = sum_{k in allowed, k<=K} g_K[m-k] / m, g_K[0]=1.
Sim validates at n=100 (reps 100000) and n=20.
"""
import math
import random
import statistics


def d(m):
    return sum((-1) ** j / math.factorial(j) for j in range(m + 1))


def mean_cycles_cond(n, forbidden=frozenset({1})):
    """E[#cycles | no cycle length in forbidden] via component formula.

    E[#k-cycles * 1{no forbidden}] = (1/k) * P(no forbidden in rest n-k)
    only when k not forbidden; the rest probability uses inclusion over
    forbidden lengths via exponential formula DP below (prob_no_forbidden).
    """
    p_all = prob_no_forbidden(n, forbidden)
    total = 0.0
    for k in range(1, n + 1):
        if k in forbidden:
            continue
        total += prob_no_forbidden(n - k, forbidden) / (k * p_all)
    return total


def prob_no_forbidden(n, forbidden):
    # DP: p[0]=1; p[m] = sum_{k not forbidden} p[m-k]/m
    p = [0.0] * (n + 1)
    p[0] = 1.0
    for m in range(1, n + 1):
        p[m] = sum(p[m - k] for k in range(1, m + 1) if k not in forbidden) / m
    return p[n]


def longest_cdf(n, forbidden=frozenset()):
    """Return list cdf[K] = P(longest cycle <= K | no forbidden lengths)."""
    p_all = prob_no_forbidden(n, forbidden)
    cdf = []
    for K in range(n + 1):
        g = [0.0] * (n + 1)
        g[0] = 1.0
        for m in range(1, n + 1):
            g[m] = sum(g[m - k] for k in range(1, min(K, m) + 1)
                       if k not in forbidden) / m
        cdf.append(g[n] / p_all if p_all > 0 else float("nan"))
    return cdf


def mean_longest(n, forbidden=frozenset()):
    cdf = longest_cdf(n, forbidden)
    # E[L] = sum_{K>=0} P(L > K)
    return sum(1.0 - cdf[K] for K in range(n))


def sim(n, reps, seed):
    rng = random.Random(seed)
    der_cycles, all_cycles = [], []
    der_long, all_long = [], []
    n_der = 0
    for _ in range(reps):
        perm = list(range(n))
        rng.shuffle(perm)
        seen = [False] * n
        cycles = 0
        longest = 0
        fixed = 0
        for i in range(n):
            if seen[i]:
                continue
            cycles += 1
            length = 0
            j = i
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            if length == 1:
                fixed += 1
            longest = max(longest, length)
        all_cycles.append(cycles)
        all_long.append(longest)
        if fixed == 0:
            n_der += 1
            der_cycles.append(cycles)
            der_long.append(longest)
    return {
        "p_der": n_der / reps,
        "mean_cycles_all": statistics.mean(all_cycles),
        "median_cycles_all": statistics.median(all_cycles),
        "mean_cycles_der": statistics.mean(der_cycles),
        "median_cycles_der": statistics.median(der_cycles),
        "var_cycles_der": statistics.variance(der_cycles),
        "mean_long_all": statistics.mean(all_long),
        "mean_long_der": statistics.mean(der_long),
        "p_long_gt_half_der": sum(1 for x in der_long if x > n / 2) / len(der_long),
        "n_der": n_der,
    }


def main():
    for n in (20, 100):
        Hn = sum(1 / k for k in range(1, n + 1))
        print(f"n={n} exact P(der)={d(n):.6f} H_n={Hn:.4f} "
              f"E[cycles|der]={mean_cycles_cond(n):.4f} "
              f"corr={mean_cycles_cond(n) - (Hn - 1):.4f}")
        ml_all = mean_longest(n)
        ml_der = mean_longest(n, frozenset({1}))
        cdf_der = longest_cdf(n, frozenset({1}))
        print(f"n={n} exact E[longest]={ml_all:.4f} ({ml_all/n:.4f}/n) "
              f"E[longest|der]={ml_der:.4f} ({ml_der/n:.4f}/n) "
              f"diff/n={(ml_der-ml_all)/n:+.5f} "
              f"P(longest>{n//2}|der)={1-cdf_der[n//2]:.4f}")
    r = sim(100, 100000, seed=797)
    print("sim n=100 reps=100000:", {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in r.items()})
    print(f"sim SE p_der={math.sqrt(r['p_der']*(1-r['p_der'])/100000):.4f} "
          f"SE mean_cycles_der={math.sqrt(r['var_cycles_der']/r['n_der']):.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Transfer K(asymmetry) x E(rescue): capture-recapture estimators.

Petersen Nhat = n1*n2/m, Chapman = (n1+1)(n2+1)/(m+1)-1, m hypergeometric.
Exact distribution via math.comb; binomial (with replacement) alternative;
unequal split robustness; simulation for SE of the mean.
"""
import math
import random
import statistics


def hyper_pmf(N, n1, n2):
    """P(m=k) for k in support, exact via comb ratios in log space."""
    lo = max(0, n1 + n2 - N)
    hi = min(n1, n2)
    out = {}
    denom = math.comb(N, n2)
    for k in range(lo, hi + 1):
        out[k] = math.comb(n1, k) * math.comb(N - n1, n2 - k) / denom
    return out


def binom_pmf(N, n1, n2):
    p = n1 / N
    return {k: math.comb(n2, k) * p**k * (1 - p) ** (n2 - k)
            for k in range(n2 + 1)}


def petersen(n1, n2, m):
    return n1 * n2 / m


def chapman(n1, n2, m):
    return (n1 + 1) * (n2 + 1) / (m + 1) - 1


def dist_stats(pmf, fn, n1, n2, condition_positive=True):
    """Mean/median of fn(n1,n2,m) under pmf. Petersen needs m>0."""
    items = []
    for m, p in sorted(pmf.items()):
        if condition_positive and m == 0:
            continue
        items.append((fn(n1, n2, m), p))
    tot = sum(p for _, p in items)
    mean = sum(v * p for v, p in items) / tot
    var = sum(p * (v - mean) ** 2 for v, p in items) / tot
    # median: smallest value with cumulative >= 0.5 (values decreasing in m,
    # so sort by value)
    cum = 0.0
    median = None
    for v, p in sorted(items):
        cum += p / tot
        if cum >= 0.5:
            median = v
            break
    return {"mean": mean, "sd": math.sqrt(var), "median": median,
            "p_cond": tot}


def tail_prob(pmf, thresh_m):
    return sum(p for m, p in pmf.items() if m <= thresh_m)


def sim_mean_se(N, n1, n2, reps=200000, seed=771):
    rng = random.Random(seed)
    vals = []
    pop = [1] * n1 + [0] * (N - n1)
    for _ in range(reps):
        m = sum(rng.sample(pop, n2))
        if m > 0:
            vals.append(petersen(n1, n2, m))
    return statistics.mean(vals), statistics.stdev(vals) / math.sqrt(len(vals))


def main():
    N = 1000
    for (n1, n2, label) in [(100, 100, "dense equal"),
                            (30, 30, "sparse equal"),
                            (50, 200, "unequal 50/200")]:
        pmf = hyper_pmf(N, n1, n2)
        pet = dist_stats(pmf, petersen, n1, n2)
        cha = dist_stats(pmf, chapman, n1, n2, condition_positive=False)
        print(f"{label} n1={n1} n2={n2} P(m=0)={pmf.get(0,0):.6f} "
              f"E[m]={sum(m*p for m,p in pmf.items()):.3f}")
        print(f"  Petersen cond mean={pet['mean']:.2f} sd={pet['sd']:.2f} "
              f"median={pet['median']:.2f}")
        print(f"  Chapman  mean={cha['mean']:.2f} sd={cha['sd']:.2f} "
              f"median={cha['median']:.2f}")
    pmf = hyper_pmf(N, 100, 100)
    print(f"P(Petersen>1500)=P(m<=6)={tail_prob(pmf,6):.4f}")
    bpmf = binom_pmf(N, 100, 100)
    bpet = dist_stats(bpmf, petersen, 100, 100)
    hpet = dist_stats(pmf, petersen, 100, 100)
    print(f"binomial alternative Petersen mean={bpet['mean']:.2f} "
          f"diff vs hyper={bpet['mean']-hpet['mean']:.2f}")
    mean, se = sim_mean_se(N, 100, 100)
    print(f"sim Petersen mean={mean:.2f} SE={se:.2f} (exact {hpet['mean']:.2f})")


if __name__ == "__main__":
    main()

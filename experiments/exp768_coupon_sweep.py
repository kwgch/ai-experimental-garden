#!/usr/bin/env python3
"""exp768 (follow-up to 767): partial collection and unequal probabilities.

Partial: time to reach 90/99 of 100 types (stage sums), distinct count
after 100 / missing after 519 draws (actual draws).
Unequal: two groups (50 at p=0.018, 50 at p=0.002), one extreme rare
type (p=0.0001), Zipf p_i ~ 1/i. Unequal cases via exponential clocks
(Poissonization, total rate 1).
"""
import math
import random
import statistics


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def partial_mean(n, m):
    """Mean time to collect m of n types: n*(H_n - H_{n-m})."""
    return n * (harmonic(n) - harmonic(n - m))


def distinct_mean(n, t):
    return n * (1.0 - (1.0 - 1.0 / n) ** t)


def zipf_probs(n=100):
    w = [1.0 / i for i in range(1, n + 1)]
    s = sum(w)
    return [x / s for x in w]


def geom(rng, p):
    if p >= 1.0:
        return 1
    return int(math.log(1.0 - rng.random()) / math.log(1.0 - p)) + 1


def partial_sim(n=100, reps=100000, seed=769):
    rng = random.Random(seed)
    t90, t99, t100 = [], [], []
    for _ in range(reps):
        cum = 0
        for collected in range(1, n + 1):
            cum += geom(rng, (n - collected + 1) / n)
            if collected == 90:
                t90.append(cum)
            elif collected == 99:
                t99.append(cum)
            elif collected == 100:
                t100.append(cum)
    return (statistics.fmean(t90), statistics.median(t90),
            statistics.fmean(t99), statistics.fmean(t100))


def distinct_sim(n=100, reps=5000, seed=770):
    rng = random.Random(seed)
    d100, miss519 = [], []
    for _ in range(reps):
        seen = set()
        for t in range(1, 520):
            seen.add(rng.randrange(n))
            if t == 100:
                d100.append(len(seen))
        miss519.append(n - len(seen))
    return statistics.fmean(d100), statistics.fmean(miss519)


def max_of_iid_exp(rng, rate, m):
    return -math.log(1.0 - rng.random() ** (1.0 / m)) / rate


def two_group(reps=100000, seed=771):
    rng = random.Random(seed)
    vals = [max(max_of_iid_exp(rng, 0.018, 50),
                max_of_iid_exp(rng, 0.002, 50)) for _ in range(reps)]
    return statistics.fmean(vals), statistics.median(vals)


def extreme_rare(reps=100000, seed=772):
    rng = random.Random(seed)
    a = (1.0 - 0.0001) / 99
    vals = [max(rng.expovariate(0.0001), max_of_iid_exp(rng, a, 99))
            for _ in range(reps)]
    return statistics.fmean(vals), statistics.median(vals)


def zipf_sim(reps=30000, seed=773):
    rng = random.Random(seed)
    probs = zipf_probs()
    vals = []
    for _ in range(reps):
        vals.append(max(rng.expovariate(p) for p in probs))
    return statistics.fmean(vals), statistics.median(vals)


def main():
    print(f"analytic partial90={partial_mean(100,90):.2f} partial99={partial_mean(100,99):.2f} "
          f"distinct100={distinct_mean(100,100):.2f} missing519={100-distinct_mean(100,519):.3f}")
    m90, med90, m99, m100 = partial_sim()
    print(f"sim t90 mean={m90:.2f} median={med90:.1f} t99 mean={m99:.2f} t100 mean={m100:.2f} "
          f"ratio90={m90/m100:.4f} ratio99={m99/m100:.4f}")
    d100, miss = distinct_sim()
    print(f"sim distinct@100={d100:.2f} missing@519={miss:.3f}")
    m, med = two_group()
    print(f"two_group mean={m:.1f} median={med:.1f} median/mean={med/m:.4f}")
    m, med = extreme_rare()
    print(f"extreme_rare mean={m:.1f} median={med:.1f} mean/median={m/med:.4f}")
    m, med = zipf_sim()
    print(f"zipf mean={m:.1f} median={med:.1f} ratio_to_uniform={m/(100*harmonic(100)):.3f}")


if __name__ == "__main__":
    main()

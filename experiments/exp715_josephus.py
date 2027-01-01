"""Josephus survivor fraction: sawtooth cycles, sampling measure, resets.

J(n) 0-indexed via J(1)=0, J(n)=(J(n-1)+k) mod n.
Fraction = J(n)/n. Log grid = 2000 exp-spaced n in [1e4, 2e5].
"""
import math, random, statistics

def josephus_upto(N, k):
    J = [0]*(N+1)
    j = 0
    for n in range(2, N+1):
        j = (j + k) % n
        J[n] = j
    return J

def brute_survivor(n, k):
    circle = list(range(n)); idx = 0
    while len(circle) > 1:
        idx = (idx + k - 1) % len(circle)
        circle.pop(idx)
    return circle[0]

def log_grid(lo=10000, hi=200000, m=2000):
    return sorted({round(math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*i/(m-1)))
                   for i in range(m)})

def frac_stats(J, ns):
    fr = [J[n]/n for n in ns]
    return dict(mean=statistics.fmean(fr), median=statistics.median(fr),
                p_lt01=sum(f < 0.1 for f in fr)/len(fr),
                p_gt09=sum(f > 0.9 for f in fr)/len(fr), count=len(fr))

def main():
    J2 = josephus_upto(16384, 2)
    block = frac_stats(J2, range(8192, 16384))
    print("k2_block_8192_16384", {k: round(v, 6) if isinstance(v, float) else v
                                  for k, v in block.items()})
    grid = log_grid()
    for k in (3, 4):
        J = josephus_upto(200000, k)
        s = frac_stats(J, grid)
        print(f"k{k}_loggrid", {kk: round(v, 6) if isinstance(v, float) else v
                                for kk, v in s.items()})
        if k == 3:
            resets = [n for n in range(1001, 200001) if J[n] == 0]
            ratios = [b/a for a, b in zip(resets, resets[1:])]
            print("k3_resets_gt1000", resets)
            print("k3_reset_ratio_median", round(statistics.median(ratios), 6),
                  "mean", round(statistics.fmean(ratios), 6))
            deltas = [abs(J[n+1]-J[n]) for n in range(10000, 200000)]
            print("k3_abs_delta_median", statistics.median(deltas),
                  "mean", round(statistics.fmean(deltas), 6),
                  "max", max(deltas))
            print("k3_last_person_survives_count_le200k",
                  sum(1 for n in range(1, 200001) if J[n] == n-1))
            print("k3_uniform_n_1e4_2e5", {kk: round(v, 6) if isinstance(v, float) else v
                  for kk, v in frac_stats(J, range(10000, 200001)).items()})
    # alternative mechanism: random elimination order -> uniform survivor
    rng = random.Random(715)
    fr = [rng.randrange(1000)/1000 for _ in range(20000)]
    print("random_elim_n1000_reps20000 mean", round(statistics.fmean(fr), 6),
          "se", round(statistics.pstdev(fr)/math.sqrt(len(fr)), 6),
          "p_lt01", round(sum(f < 0.1 for f in fr)/len(fr), 6),
          "median", round(statistics.median(fr), 6))

if __name__ == "__main__":
    main()

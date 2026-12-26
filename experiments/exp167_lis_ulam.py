#!/usr/bin/env python3
"""exp167: LIS of random permutation (Ulam) vs finite-alphabet LNDS.

Predictions 1011-1017 recorded before running.
Centre check: positions n, LIS is a max over chains (not a mean);
mean/median/skew reported separately because TW tail is asymmetric.
"""
import bisect, math, random, statistics, sys

def lis_len(seq):
    tails = []
    for x in seq:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)

def lnds_len(seq):
    tails = []
    for x in seq:
        i = bisect.bisect_right(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)

def skew(xs):
    m = statistics.fmean(xs); sd = statistics.pstdev(xs)
    return sum(((x - m) / sd) ** 3 for x in xs) / len(xs)

def summarise(label, xs, scale):
    m = statistics.fmean(xs); sd = statistics.pstdev(xs)
    se = sd / math.sqrt(len(xs))
    print(f"{label}: trials={len(xs)} mean={m:.4f} SE={se:.4f} median={statistics.median(xs):.1f} "
          f"sd={sd:.4f} skew={skew(xs):.4f} min={min(xs)} max={max(xs)} "
          f"mean/scale={m/scale:.5f} sd/n^(1/6)={sd:.4f}", flush=True)
    return m, sd

def main():
    scale_factor = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = random.Random(16720261226)
    results = {}
    for n, trials in [(100, 8000), (400, 6000), (1600, 4000), (6400, 2000)]:
        t = max(50, int(trials * scale_factor))
        xs = []
        for _ in range(t):
            perm = list(range(n)); rng.shuffle(perm)
            xs.append(lis_len(perm))
        m, sd = summarise(f"LIS n={n}", xs, 2 * math.sqrt(n))
        print(f"  sd/n^(1/6)={sd / n ** (1/6):.4f} (mean-2sqrt(n))/n^(1/6)={(m - 2*math.sqrt(n)) / n ** (1/6):.4f}", flush=True)
        results[n] = (m, sd, xs)
    print(f"sd ratio n6400/n100 = {results[6400][1] / results[100][1]:.4f}", flush=True)
    # robustness: decreasing subsequence at n=1600 (exact symmetry)
    n, t = 1600, max(50, int(4000 * scale_factor))
    xs = []
    for _ in range(t):
        perm = list(range(n)); rng.shuffle(perm)
        xs.append(lis_len([-x for x in perm]))
    m_lds, _ = summarise("LDS n=1600", xs, 2 * math.sqrt(n))
    print(f"LIS-LDS mean ratio diff = {(results[1600][0]-m_lds)/(2*math.sqrt(n)):.5f}", flush=True)
    # separate seed check at n=1600
    rng2 = random.Random(999167)
    xs = []
    for _ in range(max(50, int(1000 * scale_factor))):
        perm = list(range(n)); rng2.shuffle(perm)
        xs.append(lis_len(perm))
    summarise("LIS n=1600 seed2", xs, 2 * math.sqrt(n))
    # finite alphabet LNDS
    for k in (2, 4, 10):
        t = max(50, int(2000 * scale_factor))
        xs = [lnds_len([rng.randrange(k) for _ in range(n)]) for _ in range(t)]
        m, sd = summarise(f"LNDS k={k} n={n}", xs, n)
        print(f"  (mean-n/k)/sqrt(n) = {(m - n/k) / math.sqrt(n):.4f}", flush=True)

if __name__ == "__main__":
    main()

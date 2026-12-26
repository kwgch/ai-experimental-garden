#!/usr/bin/env python3
"""exp171: random linear code minimum distance vs unstructured code.
Predictions 1037-1044 recorded before running.
Centre check: n bit positions, 2^k codewords; mean/median/distribution of
minimum distance reported separately (no heavy tail expected).
Alternative mechanism: same size -> same min distance (unstructured control).
Robustness: n=80, k=20 (same rate 0.25 as n=40,k=10, longer block).
"""
import random, statistics, sys
from collections import Counter

def linear_min_weight(n, k, rng):
    rows = [rng.getrandbits(n) for _ in range(k)]
    cw = 0
    best = n + 1
    count_best = 0
    prev_gray = 0
    for i in range(1, 1 << k):
        gray = i ^ (i >> 1)
        changed = gray ^ prev_gray
        bit = changed.bit_length() - 1
        cw ^= rows[bit]
        prev_gray = gray
        w = cw.bit_count()
        if w < best:
            best, count_best = w, 1
        elif w == best:
            count_best += 1
    return best, count_best

def unstructured_min_dist(n, m, rng):
    words = [rng.getrandbits(n) for _ in range(m)]
    best = n + 1
    for i in range(m):
        wi = words[i]
        for j in range(i + 1, m):
            d = (wi ^ words[j]).bit_count()
            if d < best:
                best = d
                if best <= 1:
                    return best
    return best

def report(label, vals):
    mean = statistics.fmean(vals)
    se = statistics.pstdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    dist = dict(sorted(Counter(vals).items()))
    print(f"{label}: trials={len(vals)} mean={mean:.4f} SE={se:.4f} "
          f"median={statistics.median(vals)} dist={dist}", flush=True)
    return mean

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(2, int(x * scale))
    rng = random.Random(171)
    report("linear n=40 k=10", [linear_min_weight(40, 10, rng)[0] for _ in range(t(200))])
    report("linear n=40 k=16", [linear_min_weight(40, 16, rng)[0] for _ in range(t(100))])
    vals20 = [linear_min_weight(40, 20, rng)[0] for _ in range(t(40))]
    report("linear n=40 k=20", vals20)
    print(f"linear n=40 k=20 P(min<=4)={sum(v <= 4 for v in vals20)/len(vals20):.4f}", flush=True)
    report("unstructured n=40 M=1024",
           [unstructured_min_dist(40, 1024, rng) for _ in range(t(60))])
    report("linear n=80 k=20 (robustness)",
           [linear_min_weight(80, 20, rng)[0] for _ in range(t(30))])
    rng2 = random.Random(1171)
    report("altseed linear n=40 k=20",
           [linear_min_weight(40, 20, rng2)[0] for _ in range(t(20))])
    report("altseed unstructured n=40 M=1024",
           [unstructured_min_dist(40, 1024, rng2) for _ in range(t(30))])

if __name__ == "__main__":
    main()

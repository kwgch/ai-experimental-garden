"""exp376: MSD radix sort with small-bucket insertion-sort cutoff
(Uncertainty375).

MSD 8 bits/level, 32-bit keys. A bucket of size m<=s (or depth 4) is
finished by insertion sort; expected comparisons for a random permutation
modelled as m(m-1)/4. Otherwise the bucket is expanded: visits += m,
bucket_touches += 256 (count array). cost = visits + w*bucket_touches
+ insertion comparisons. Centres (script-checked): uniform n=200000,
level-2 bucket mean lam=200000/65536=3.05, insertion/n at s>=16 is
65536*lam^2/4/200000=0.76, visits=2, bucket touches=(1+256)*256/n=0.33,
total 3.09 vs LSD b16 4.655 (exp373). P(Poisson(3.05)>4)=0.19 gives the
s=4 bucket-touch cliff ~15.9/n. Alternative: cutoff never beats LSD.
Robustness: cluster keys, n=20000, bucket-touch weight w in {1,0.1,0.01}.
"""
import os, random, statistics
from collections import Counter

SCALE = float(os.environ.get("SCALE", "1"))

def insertion_comp(m):
    return m * (m - 1) / 4.0

def msd_cost(keys, s):
    """Returns (visits, bucket_touches, insertion_comparisons)."""
    visits = 0; bucket = 0; ins = 0.0
    # stack of (prefix_counts at depth) handled by grouping keys per node:
    # node = (list_of_keys, depth); total work O(levels*n) per s.
    stack = [(keys, 0)]
    while stack:
        node, depth = stack.pop()
        m = len(node)
        if m <= s or depth == 4:
            ins += insertion_comp(m)
            continue
        visits += m; bucket += 256
        shift = 24 - 8 * depth
        groups = {}
        for k in node:
            groups.setdefault((k >> shift) & 0xFF, []).append(k)
        for g in groups.values():
            stack.append((g, depth + 1))
    return visits, bucket, ins

def gen(kind, n, rng):
    if kind == "uniform":
        return [rng.getrandbits(32) for _ in range(n)]
    if kind == "cluster":
        return [0xABCD0000 | rng.getrandbits(16) for _ in range(n)]
    raise ValueError(kind)

def main():
    n = int(200000 * SCALE) or 20000
    reps = 3
    print(f"n={n} reps={reps} LSD_b16_ref=4.655")
    for kind, nn in (("uniform", n), ("cluster", n), ("uniform", n // 10)):
        for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 1024):
            totals = {1.0: [], 0.1: [], 0.01: []}
            comps = []
            for r in range(reps):
                keys = gen(kind, nn, random.Random(1000 + r))
                v, b, ins = msd_cost(keys, s)
                comps.append((v / nn, b / nn, ins / nn))
                for w in totals:
                    totals[w].append((v + w * b + ins) / nn)
            mv, mb, mi = (statistics.mean(c[i] for c in comps) for i in range(3))
            print(f"{kind} n={nn} s={s}: visits/n={mv:.3f} bucket/n={mb:.3f} "
                  f"ins/n={mi:.3f} total_w1={statistics.mean(totals[1.0]):.3f} "
                  f"sd={statistics.pstdev(totals[1.0]):.4f} "
                  f"total_w0.1={statistics.mean(totals[0.1]):.3f} "
                  f"total_w0.01={statistics.mean(totals[0.01]):.3f}")

if __name__ == "__main__":
    main()

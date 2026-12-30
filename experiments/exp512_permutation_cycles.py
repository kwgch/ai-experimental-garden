"""exp512: random permutation cycles vs records (same H_n law, different geometry).
Largest cycle fraction ~ Golomb-Dickman 0.6243; records in one-line form
vs cycle count correlation in the same permutation.
"""
import math, random, statistics

def cycle_stats(p):
    n = len(p); seen = [False] * n; cycles = 0; largest = 0; fixed = 0
    for i in range(n):
        if seen[i]: continue
        cycles += 1; j, size = i, 0
        while not seen[j]:
            seen[j] = True; j = p[j]; size += 1
        largest = max(largest, size)
        if size == 1: fixed += 1
    return cycles, largest, fixed

def record_count(p):
    cnt, mx = 0, -1
    for x in p:
        if x > mx: mx, cnt = x, cnt + 1
    return cnt

def corr(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den

def main(reps=4000, n=10000, seed=512):
    rng = random.Random(seed)
    cyc, frac, rec = [], [], []
    gt_half = gt_09 = no_fixed = 0
    for _ in range(reps):
        p = list(range(n)); rng.shuffle(p)
        c, largest, fixed = cycle_stats(p)
        cyc.append(c); frac.append(largest / n); rec.append(record_count(p))
        gt_half += largest > n / 2; gt_09 += largest > 0.9 * n; no_fixed += fixed == 0
    print(f"reps={reps} n={n}")
    print(f"cycle_count mean={statistics.mean(cyc):.4f} sd={statistics.pstdev(cyc):.4f}")
    print(f"largest_frac mean={statistics.mean(frac):.4f} median={statistics.median(frac):.4f} sd={statistics.pstdev(frac):.4f}")
    print(f"p_largest_gt_half={gt_half/reps:.4f} p_largest_gt_0.9={gt_09/reps:.4f}")
    print(f"p_no_fixed={no_fixed/reps:.4f}")
    print(f"corr_cycles_largest={corr(cyc, frac):.4f}")
    print(f"corr_records_cycles={corr(rec, cyc):.4f} record_mean={statistics.mean(rec):.4f}")

if __name__ == "__main__":
    main()

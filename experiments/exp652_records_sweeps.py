"""exp652: record count scaling in n, and ties (discrete values m levels).

With ties (strict records, values uniform on 1..m), expected records
tend to H_m regardless of n: each level v is a record iff the first
draw >= v equals v, probability 1/(m-v+1).
"""
import math
import random
import statistics


def count_records(seq):
    best, c = -math.inf, 0
    for v in seq:
        if v > best:
            best, c = v, c + 1
    return c


def run(seed=652):
    rng = random.Random(seed)
    for n, reps in [(10, 40000), (100, 40000), (10000, 4000)]:
        base = list(range(n))
        counts = []
        for _ in range(reps):
            rng.shuffle(base)
            counts.append(count_records(base))
        h = sum(1 / i for i in range(1, n + 1))
        print(f"n={n} reps={reps} count mean={statistics.fmean(counts):.4f} "
              f"median={statistics.median(counts)} H_n={h:.4f}")
    for m in (5, 10, 20, 100):
        reps, n = 20000, 1000
        counts = [count_records([rng.randrange(m) for _ in range(n)])
                  for _ in range(reps)]
        h = sum(1 / i for i in range(1, m + 1))
        print(f"ties m={m} n={n} reps={reps} count mean={statistics.fmean(counts):.4f} "
              f"median={statistics.median(counts)} H_m={h:.4f}")
    # last-record deciles, n=1000
    n, reps = 1000, 20000
    base = list(range(n))
    dec = [0] * 10
    for _ in range(reps):
        rng.shuffle(base)
        best, last = -1, 1
        for i, v in enumerate(base, 1):
            if v > best:
                best, last = v, i
        dec[min(9, (last - 1) * 10 // n)] += 1
    print("last-record deciles:", " ".join(f"{d/reps:.3f}" for d in dec))


if __name__ == "__main__":
    run()

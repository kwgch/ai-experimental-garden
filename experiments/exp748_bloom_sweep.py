"""exp748: Bloom sweep - bits/item scaling, small-filter variance, double
hashing, counting Bloom deletion, overload, bias exponent sweep."""
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp747_bloom import BiasedSampler, build, fp_rate, theory_fp


def realized_fps(m, n, k, reps, q, rng, **kw):
    fps = []
    for _ in range(reps):
        bits, _ = build(m, n, k, rng, **kw)
        fps.append(fp_rate(bits, m, k, q, rng, **kw))
    return fps


def double_hash_fp(m, n, k, reps, q, rng):
    fps = []
    for _ in range(reps):
        bits = bytearray(m)
        for _ in range(n):
            h1 = rng.randrange(m)
            h2 = rng.randrange(1, m)
            for i in range(k):
                bits[(h1 + i * h2) % m] = 1
        hits = 0
        for _ in range(q):
            h1 = rng.randrange(m)
            h2 = rng.randrange(1, m)
            if all(bits[(h1 + i * h2) % m] for i in range(k)):
                hits += 1
        fps.append(hits / q)
    return fps


def counting_bloom(m, n, k, delete, q, rng):
    counters = [0] * m
    members = []
    for _ in range(n):
        pos = [rng.randrange(m) for _ in range(k)]
        members.append(pos)
        for p in pos:
            counters[p] += 1
    for pos in members[:delete]:
        for p in pos:
            counters[p] -= 1
    fn = sum(1 for pos in members[delete:] if not all(counters[p] > 0 for p in pos))
    hits = 0
    for _ in range(q):
        pos = [rng.randrange(m) for _ in range(k)]
        if all(counters[p] > 0 for p in pos):
            hits += 1
    return fn / (n - delete), hits / q


def main():
    rng = random.Random(748)
    n = 10000

    print("== bits/item scaling at optimal integer k ==")
    for b, k in ((4, 3), (8, 6), (16, 11)):
        m = b * n
        fps = realized_fps(m, n, k, reps=20, q=20000, rng=rng)
        print(f"b={b} k={k} fp={statistics.fmean(fps):.6f} median={statistics.median(fps):.6f} "
              f"theory={theory_fp(k, b):.6f}")

    print("== small vs large filter realized-FP CV (k=6) ==")
    small = realized_fps(800, 100, 6, reps=200, q=2000, rng=rng)
    large = realized_fps(80000, 10000, 6, reps=40, q=10000, rng=rng)
    for name, fps in (("small n=100", small), ("large n=10000", large)):
        print(f"{name} fp mean={statistics.fmean(fps):.5f} median={statistics.median(fps):.5f} "
              f"cv={statistics.pstdev(fps)/statistics.fmean(fps):.4f}")

    print("== double hashing vs independent (b=8,k=6) ==")
    dh = double_hash_fp(80000, n, 6, reps=20, q=10000, rng=rng)
    print(f"double fp={statistics.fmean(dh):.5f} theory_indep={theory_fp(6, 8):.5f} "
          f"ratio={statistics.fmean(dh)/theory_fp(6, 8):.4f}")

    print("== counting Bloom deletion of 1000/10000 (reps=10) ==")
    fns, fps = [], []
    for _ in range(10):
        fn, fp = counting_bloom(80000, n, 6, 1000, 10000, rng)
        fns.append(fn)
        fps.append(fp)
    print(f"fn={statistics.fmean(fns):.5f} fp_after={statistics.fmean(fps):.5f} "
          f"theory_b8={theory_fp(6, 8):.5f} theory_n9000={theory_fp(6, 80000/9000):.5f}")

    print("== overload: insert 2n into m=80000 ==")
    for k in (6, 3):
        fps = realized_fps(80000, 20000, k, reps=20, q=10000, rng=rng)
        print(f"k={k} fp={statistics.fmean(fps):.5f} theory_b4={theory_fp(k, 4):.5f}")

    print("== bias exponent sweep (b=8,k=6,reps=15,q=5000) ==")
    for alpha in (0.3, 0.7):
        sampler = BiasedSampler(80000, alpha)
        fps = realized_fps(80000, n, 6, reps=15, q=5000, rng=rng, sampler=sampler)
        print(f"alpha={alpha} fp={statistics.fmean(fps):.5f} median={statistics.median(fps):.5f}")


if __name__ == "__main__":
    main()

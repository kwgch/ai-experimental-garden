"""exp747: Bloom filter FP, flat optimum, biased hash, FP correlation, naive deletion.

Normal slot. b=m/n=8, n=10000, m=80000.
Alternative mechanism: partitioned Bloom (each hash owns a segment).
Robustness: biased hash p_i proportional to (i+1)^-0.5.
Mean/median of realized FP across filter realizations.
"""
import bisect
import math
import random
import statistics


def theory_fp(k, b):
    return (1.0 - math.exp(-k / b)) ** k


def theory_fill(k, b):
    return 1.0 - math.exp(-k / b)


class BiasedSampler:
    def __init__(self, m, alpha):
        cum = []
        s = 0.0
        for i in range(m):
            s += (i + 1) ** (-alpha)
            cum.append(s)
        self.cum = cum
        self.total = s

    def draw(self, rng):
        return bisect.bisect_left(self.cum, rng.random() * self.total)


def build(m, n, k, rng, sampler=None, partitioned=False):
    bits = bytearray(m)
    members = []
    seg = m // k if partitioned else m
    for _ in range(n):
        if partitioned:
            pos = [j * seg + rng.randrange(seg) for j in range(k)]
        elif sampler is not None:
            pos = [sampler.draw(rng) for _ in range(k)]
        else:
            pos = [rng.randrange(m) for _ in range(k)]
        members.append(pos)
        for p in pos:
            bits[p] = 1
    return bits, members


def fp_rate(bits, m, k, q, rng, sampler=None, partitioned=False):
    seg = m // k if partitioned else m
    hits = 0
    for _ in range(q):
        if partitioned:
            pos = [j * seg + rng.randrange(seg) for j in range(k)]
        elif sampler is not None:
            pos = [sampler.draw(rng) for _ in range(k)]
        else:
            pos = [rng.randrange(m) for _ in range(k)]
        if all(bits[p] for p in pos):
            hits += 1
    return hits / q


def main():
    n, m = 10000, 80000
    b = m / n
    rng = random.Random(747)

    print("== k sweep (reps=30 filters, q=5000) ==")
    sweep = {}
    for k in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
        fps = []
        for _ in range(30):
            bits, _ = build(m, n, k, rng)
            fps.append(fp_rate(bits, m, k, 5000, rng))
        sweep[k] = statistics.fmean(fps)
        print(f"k={k} fp_mean={sweep[k]:.5f} theory={theory_fp(k, b):.5f} "
              f"se={statistics.pstdev(fps)/math.sqrt(len(fps)):.5f}")

    print("== realized FP distribution at k=6 (reps=60, q=10000) ==")
    fps, fills = [], []
    for _ in range(60):
        bits, _ = build(m, n, 6, rng)
        fills.append(sum(bits) / m)
        fps.append(fp_rate(bits, m, 6, 10000, rng))
    fps_sorted = sorted(fps)
    print(f"fp mean={statistics.fmean(fps):.5f} median={statistics.median(fps):.5f} "
          f"p90={fps_sorted[int(0.9*len(fps))]:.5f} cv={statistics.pstdev(fps)/statistics.fmean(fps):.4f} "
          f"theory={theory_fp(6, b):.5f}")
    print(f"fill mean={statistics.fmean(fills):.5f} median={statistics.median(fills):.5f} "
          f"theory={theory_fill(6, b):.5f}")

    print("== partitioned alternative (k=6, reps=30, q=5000) ==")
    fps_p = []
    for _ in range(30):
        bits, _ = build(m, n, 6, rng, partitioned=True)
        fps_p.append(fp_rate(bits, m, 6, 5000, rng, partitioned=True))
    print(f"partitioned fp={statistics.fmean(fps_p):.5f} ratio_to_shared={statistics.fmean(fps_p)/sweep[6]:.4f}")

    print("== biased hash alpha=0.5 (k=6, reps=20, q=5000) ==")
    sampler = BiasedSampler(m, 0.5)
    fps_b, fills_b = [], []
    for _ in range(20):
        bits, _ = build(m, n, 6, rng, sampler=sampler)
        fills_b.append(sum(bits) / m)
        fps_b.append(fp_rate(bits, m, 6, 5000, rng, sampler=sampler))
    print(f"biased fp={statistics.fmean(fps_b):.5f} fill={statistics.fmean(fills_b):.5f} "
          f"ratio_to_uniform={statistics.fmean(fps_b)/sweep[6]:.3f}")

    print("== FP correlation: query pairs sharing 1 of 6 hashes ==")
    bits, _ = build(m, n, 6, rng)
    pairs = 200000
    one = both = 0
    for _ in range(pairs):
        shared = rng.randrange(m)
        a = [shared] + [rng.randrange(m) for _ in range(5)]
        c = [shared] + [rng.randrange(m) for _ in range(5)]
        fa = all(bits[p] for p in a)
        fc = all(bits[p] for p in c)
        if fa:
            one += 1
            if fc:
                both += 1
    f = sum(bits) / m
    print(f"P(fp)={one/pairs:.5f} P(both|one)={both/max(one,1):.5f} theory_f5={f**5:.5f} fill={f:.5f}")

    print("== naive deletion: clear bits of 1000 of 10000 members (reps=20) ==")
    fns = []
    for _ in range(20):
        bits, members = build(m, n, 6, rng)
        for pos in members[:1000]:
            for p in pos:
                bits[p] = 0
        fn = sum(1 for pos in members[1000:] if not all(bits[p] for p in pos))
        fns.append(fn / 9000)
    print(f"false_negative_rate mean={statistics.fmean(fns):.5f} median={statistics.median(fns):.5f}")


if __name__ == "__main__":
    main()

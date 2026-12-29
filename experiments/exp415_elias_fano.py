#!/usr/bin/env python3
"""exp415: Elias-Fano space is 2+log2(d) bits/elem and blind to the
distribution -- uniform vs clustered vs Pareto gaps, gamma/Golomb
gap codes, and access cost (indexed select vs checkpoint decode).

EF: n points in [0,U), d=U/n, l=floor(log2 d); high bitvector has
n ones in n+(U>>l) bits, low part n*l bits.  Total depends only on
(n,U), never on where points sit.  Gap codes adapt: gamma wins big
when mass sits at gap=1 (clustered), but a heavy tail alone
(Pareto alpha1.5, median gap ~33) does not save it.
Alternative mechanism: EF also shrinks under clustering because the
high bitvector becomes compressible -- false for the raw stored form
(no RLE layer).  Centre check: n, d, reps explicit; bits/elem mean
and rep sd, gap mean vs median separated (clustered mean gap is set
by the 10% large gaps, median gap=1).
"""
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def ef_bits(n, U):
    l = max(0, int(math.log2(U / n))) if U > n else 0
    return (n + (U >> l) + n * l) / n, l


def gamma_len(x):
    return 2 * (x.bit_length() - 1) + 1


def golomb_len(g, m):
    q, r = divmod(g - 1, m)
    b = math.ceil(math.log2(m)) if m > 1 else 0
    cutoff = (1 << b) - m
    return q + 1 + (b - 1 if r < cutoff else b)


def gaps_uniform(n, d, rng):
    U = n * d
    pts = sorted(rng.sample(range(U), n))
    return pts, [pts[0] + 1] + [pts[i] - pts[i - 1] for i in range(1, n)]


def gaps_clustered(n, d, rng):
    gaps = []
    big = 10 * d - 9
    for _ in range(n):
        gaps.append(1 if rng.random() < 0.9
                    else max(1, int(rng.expovariate(1 / big))))
    return gaps


def gaps_pareto(n, rng):
    # alpha=1.5, xm=21.3 -> mean 3*xm ~ 64, median xm*2^(2/3) ~ 33.8
    return [max(1, int(21.3 * (1 - rng.random()) ** (-1 / 1.5)))
            for _ in range(n)]


def select_words(pts, l, rng, queries=20000):
    highpos = [(p >> l) + i for i, p in enumerate(pts)]
    scans = []
    for _ in range(queries):
        i = rng.randrange(len(pts))
        scans.append((highpos[i] % 512) // 64 + 1)
    return mean(scans), median(scans)


def main():
    n = max(2000, int(100000 * SCALE))
    reps = 4
    for d in [4, 16, 24, 64, 256, 1024]:
        bits, l = ef_bits(n, n * d)
        print(f"EF d={d} l={l} bits/elem={bits:.3f} "
              f"2+log2d={2 + math.log2(d):.3f}")
    for label, gen in [("uniform64", lambda rng: gaps_uniform(n, 64, rng)[1]),
                       ("uniform256", lambda rng: gaps_uniform(n, 256, rng)[1]),
                       ("clustered64", lambda rng: gaps_clustered(n, 64, rng)),
                       ("clustered256", lambda rng: gaps_clustered(n, 256, rng)),
                       ("pareto64", lambda rng: gaps_pareto(n, rng))]:
        gam, gol, mgap, medgap = [], [], [], []
        for r in range(reps):
            rng = random.Random(1000 + r)
            gaps = gen(rng)
            gam.append(mean(gamma_len(g) for g in gaps))
            mu = mean(gaps)
            m = max(1, round(mu * math.log(2)))
            gol.append(mean(golomb_len(g, m) for g in gaps))
            mgap.append(mu)
            medgap.append(median(gaps))
        print(f"{label}: meangap={mean(mgap):.1f} medgap={mean(medgap):.1f} "
              f"gamma={mean(gam):.3f}(sd{pstdev(gam):.3f}) "
              f"golomb={mean(gol):.3f}(sd{pstdev(gol):.3f}) reps={reps}")
    rng = random.Random(7)
    pts, _ = gaps_uniform(n, 64, rng)
    sw, smed = select_words(pts, 6, rng)
    print(f"EF select512 words mean={sw:.3f} median={smed} "
          f"gap-checkpoint128 decode steps mean=63.5")
    print("done")


if __name__ == "__main__":
    main()

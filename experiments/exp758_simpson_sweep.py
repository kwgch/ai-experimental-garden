#!/usr/bin/env python3
"""exp758: Simpson sweep - a, d, finite n, confounding by indication,
heterogeneous effects, many strata. Independent reimplementation of the
aggregate-difference formula (weights written out separately)."""
import random
import statistics

LO, HI = 0.1, 0.85


def agg(ps, allocs, ds):
    treat = sum(al * (p + d) for p, al, d in zip(ps, allocs, ds)) / sum(allocs)
    ctrl = sum((1 - al) * p for p, al in zip(ps, allocs)) / sum(1 - al for al in allocs)
    return treat - ctrl


def rate(make, reps, seed):
    rng = random.Random(seed)
    diffs = [make(rng) for _ in range(reps)]
    rev = sum(1 for x in diffs if x < 0) / reps
    return rev, statistics.fmean(diffs), statistics.median(diffs)


def main():
    reps = 200000
    for a in (0.55, 0.65, 0.75, 0.85, 0.95):
        rev, mean, med = rate(
            lambda rng, a=a: agg([rng.uniform(LO, HI), rng.uniform(LO, HI)],
                                 [a, 1 - a], [0.05, 0.05]), reps, 7580 + int(a * 100))
        formula = (1 - (0.05 / abs(2 * a - 1)) / 0.75) ** 2 / 2
        print(f"a={a} rev={rev:.4f} formula={formula:.4f} mean={mean:.4f} median={med:.4f}", flush=True)
    for d in (0.01, 0.1, 0.2):
        rev, mean, med = rate(
            lambda rng, d=d: agg([rng.uniform(LO, HI), rng.uniform(LO, HI)],
                                 [0.9, 0.1], [d, d]), reps, 7581 + int(d * 1000))
        print(f"d={d} rev={rev:.4f} mean={mean:.4f} median={med:.4f}", flush=True)
    # finite n=200, a=0.9
    def finite(rng):
        ps = [rng.uniform(LO, HI), rng.uniform(LO, HI)]
        t_num = t_den = c_num = c_den = 0
        for p, al in zip(ps, [0.9, 0.1]):
            nt = round(100 * al); nc = 100 - nt
            t_num += sum(1 for _ in range(nt) if rng.random() < p + 0.05)
            c_num += sum(1 for _ in range(nc) if rng.random() < p)
            t_den += nt; c_den += nc
        return t_num / t_den - c_num / c_den
    rev, mean, med = rate(finite, 20000, 7582)
    print(f"finite a=0.9 n=200 rev={rev:.4f} mean={mean:.4f} median={med:.4f}", flush=True)
    # confounding by indication: a_i = 0.1+0.8 p_i
    def confounded(rng):
        ps = [rng.uniform(LO, HI), rng.uniform(LO, HI)]
        return agg(ps, [0.1 + 0.8 * p for p in ps], [0.05, 0.05])
    rev, mean, med = rate(confounded, reps, 7583)
    print(f"confounded rev={rev:.4f} mean={mean:.4f} median={med:.4f}", flush=True)
    # heterogeneous effects
    rev, mean, med = rate(
        lambda rng: agg([rng.uniform(LO, HI), rng.uniform(LO, HI)],
                        [0.9, 0.1], [0.15, -0.05]), reps, 7584)
    print(f"hetero rev={rev:.4f} mean={mean:.4f} median={med:.4f}", flush=True)
    # 10 strata alternating allocation
    def ten(rng):
        ps = [rng.uniform(LO, HI) for _ in range(10)]
        allocs = [0.9 if i % 2 == 0 else 0.1 for i in range(10)]
        return agg(ps, allocs, [0.05] * 10)
    rev, mean, med = rate(ten, reps, 7585)
    print(f"10strata rev={rev:.4f} mean={mean:.4f} median={med:.4f}", flush=True)


if __name__ == "__main__":
    main()

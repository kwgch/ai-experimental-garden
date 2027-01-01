#!/usr/bin/env python3
"""exp757: Simpson reversal frequency under random baselines.

2 strata, equal sizes. Baseline p_i ~ U[0.1,0.85], stratum risk difference
+d in both. Allocation: stratum1 treated fraction a, stratum2 fraction 1-a.
Expected-rate aggregate difference = d + (2a-1)(p1-p2) exactly.
Alternatives: a=0.5 (collapsible, diff=d), finite-sample noise.
Robustness: 3 strata a=(0.9,0.5,0.1). Also OR non-collapsibility at a=0.5.
"""
import random
import statistics

LO, HI, D = 0.1, 0.85, 0.05


def agg_diff(ps, allocs, ds):
    """Expected-rate aggregate risk difference, equal stratum sizes."""
    tw = sum(allocs); cw = sum(1 - a for a in allocs)
    treat = sum(a * (p + d) for p, a, d in zip(ps, allocs, ds)) / tw
    ctrl = sum((1 - a) * p for p, a in zip(ps, allocs)) / cw
    return treat - ctrl


def reversal_rate(a, reps, seed, d=D):
    rng = random.Random(seed)
    diffs = []
    for _ in range(reps):
        p1 = rng.uniform(LO, HI); p2 = rng.uniform(LO, HI)
        diffs.append(agg_diff([p1, p2], [a, 1 - a], [d, d]))
    diffs.sort()
    rev = sum(1 for x in diffs if x < 0) / reps
    return {"a": a, "rev": rev, "mean": statistics.fmean(diffs),
            "median": diffs[reps // 2],
            "q25": diffs[reps // 4], "q75": diffs[3 * reps // 4]}


def finite_sample(a, n_total, reps, seed, d=D):
    """Binomial sampling: n_total split equally over strata, alloc a/1-a."""
    rng = random.Random(seed)
    rev = 0
    n_stratum = n_total // 2
    for _ in range(reps):
        ps = [rng.uniform(LO, HI), rng.uniform(LO, HI)]
        allocs = [a, 1 - a]
        t_num = t_den = c_num = c_den = 0
        for p, al in zip(ps, allocs):
            nt = round(n_stratum * al); nc = n_stratum - nt
            t_num += sum(1 for _ in range(nt) if rng.random() < p + d)
            c_num += sum(1 for _ in range(nc) if rng.random() < p)
            t_den += nt; c_den += nc
        if t_num / t_den - c_num / c_den < 0:
            rev += 1
    return rev / reps


def or_attenuation(theta, reps, seed):
    """a=0.5, stratum OR=theta constant; marginal OR distribution."""
    rng = random.Random(seed)
    ors = []
    for _ in range(reps):
        ps = [rng.uniform(LO, HI), rng.uniform(LO, HI)]
        pt = [theta * p / (1 - p + theta * p) for p in ps]
        t = statistics.fmean(pt); c = statistics.fmean(ps)
        ors.append((t / (1 - t)) / (c / (1 - c)))
    ors.sort()
    return {"mean": statistics.fmean(ors), "median": ors[reps // 2],
            "q25": ors[reps // 4], "q75": ors[3 * reps // 4]}


def main():
    reps = 200000
    for a in (0.9, 0.7, 0.6, 0.5):
        r = reversal_rate(a, reps, seed=7570 + int(a * 100))
        print(f"a={a} rev={r['rev']:.4f} mean={r['mean']:.4f} "
              f"median={r['median']:.4f} q25={r['q25']:.4f} q75={r['q75']:.4f} "
              f"IQR={r['q75']-r['q25']:.4f}", flush=True)
    # 3 strata robustness
    rng = random.Random(7573); rev = 0
    for _ in range(reps):
        ps = [rng.uniform(LO, HI) for _ in range(3)]
        if agg_diff(ps, [0.9, 0.5, 0.1], [D] * 3) < 0:
            rev += 1
    print(f"3strata a=(0.9,0.5,0.1) rev={rev/reps:.4f}", flush=True)
    print(f"finite a=0.5 n=2000 rev={finite_sample(0.5, 2000, 4000, 7574):.4f}",
          flush=True)
    o = or_attenuation(2.0, reps, seed=7575)
    print(f"OR theta=2 a=0.5 marginal mean={o['mean']:.4f} "
          f"median={o['median']:.4f} q25={o['q25']:.4f} q75={o['q75']:.4f}",
          flush=True)


if __name__ == "__main__":
    main()

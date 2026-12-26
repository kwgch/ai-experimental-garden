#!/usr/bin/env python3
"""Exp128: shape of the 1D voter domain-gap distribution (Unc. 131).

Reuses exp125's exact wall-annihilation Gillespie process, extended
to return signed gaps (minority/majority domains alternate, so their
counts are equal; only total lengths differ).  Gaps are scaled by the
pooled mean gap (total length / total walls), keeping mean and
median separate: exp125 found median/mean ~0.79, more even than an
exponential (0.69).  Here: quantiles, small-gap CDF ratio, per-trial
max gap, and the p=0.2 minority/majority asymmetry.
"""
import math
import random
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp125_voter_interfaces import WallSet, walls_from_spins


def simulate_signed(n, p_init, target, rng):
    """Return list of (gap, sign) at time target; sign is domain spin."""
    spins = [1 if rng.random() < p_init else -1 for _ in range(n)]
    s0 = spins[0]
    walls = WallSet(walls_from_spins(spins))
    t = 0.0
    while walls and t < target:
        dt = rng.expovariate(len(walls))
        if t + dt > target:
            break
        t += dt
        w = walls.pos[rng.randrange(len(walls))]
        q = (w + (1 if rng.random() < 0.5 else -1)) % n
        # Site 0's spin flips whenever a wall crosses it (edge n-1 <-> 0),
        # including annihilation of a length-1 domain at site 0.  (exp125
        # anchored on the initial s0; that flips the sign of m only, so
        # its sd(m) was unaffected, but signed gaps need this tracking.)
        if {w, q} == {n - 1, 0}:
            s0 = -s0
        if q in walls.idx:
            walls.remove(q)
            walls.remove(w)
        else:
            walls.move(w, q)
    if not walls:
        return [(n, s0)]
    ws = sorted(walls.pos)
    domains = []
    for k in range(len(ws)):
        start = (ws[k] + 1) % n
        length = (ws[(k + 1) % len(ws)] - ws[k]) % n
        domains.append((start, length))
    anchor = 0
    for k, (st, ln) in enumerate(domains):
        if (0 - st) % n < ln:
            anchor = k
            break
    return [(ln, s0 if (k - anchor) % 2 == 0 else -s0)
            for k, (st, ln) in enumerate(domains)]


def quantile(sorted_vals, q):
    i = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[i]


def run(n, p_init, target, trials, seed, label):
    rng = random.Random(seed)
    gaps, max_gaps, walls_per = [], [], []
    minority_len = majority_len = minority_cnt = majority_cnt = 0
    for _ in range(trials):
        signed = simulate_signed(n, p_init, target, rng)
        gs = [g for g, _ in signed]
        gaps.extend(gs)
        max_gaps.append(max(gs))
        walls_per.append(len(gs))
        for g, s in signed:
            # p_init is the +1 fraction, so minority spin is +1 if p<0.5
            if s == (1 if p_init < 0.5 else -1):
                minority_len += g; minority_cnt += 1
            else:
                majority_len += g; majority_cnt += 1
    pooled_mean = n * trials / sum(walls_per)
    sg = sorted(gaps)
    med = quantile(sg, 0.5)
    q10, q90 = quantile(sg, 0.1), quantile(sg, 0.9)
    p_lt = lambda x: sum(1 for g in gaps if g < x * pooled_mean) / len(gaps)
    cv = (math.sqrt(sum((g - pooled_mean) ** 2 for g in gaps) / len(gaps))
          / pooled_mean)
    print(f"[{label}] N={n} p={p_init} t={target} trials={trials} "
          f"walls/trial={sum(walls_per)/trials:.2f} "
          f"pooled_mean_gap={pooled_mean:.2f} median={med} "
          f"med/mean={med/pooled_mean:.4f} q10/mean={q10/pooled_mean:.4f} "
          f"q90/mean={q90/pooled_mean:.4f} cv={cv:.4f} "
          f"P(<0.1m)={p_lt(0.1):.4f} P(<0.2m)={p_lt(0.2):.4f} "
          f"ratio={p_lt(0.1)/max(p_lt(0.2),1e-9):.4f} "
          f"max_gap_mean/mean={(sum(max_gaps)/trials)/pooled_mean:.4f} "
          f"P(>3m)={sum(1 for g in gaps if g>3*pooled_mean)/len(gaps):.4f}",
          flush=True)
    if minority_cnt and majority_cnt:
        print(f"  minority_mean_gap={minority_len/minority_cnt:.2f} "
              f"majority_mean_gap={majority_len/majority_cnt:.2f} "
              f"ratio={(minority_len/minority_cnt)/(majority_len/majority_cnt):.4f} "
              f"counts={minority_cnt}/{majority_cnt}", flush=True)
    return pooled_mean


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    run(2000, 0.5, 300, max(600 // scale, 10), seed=128000, label="p=0.5")
    run(2000, 0.5, 300, max(300 // scale, 10), seed=928000, label="p=0.5 altseed")
    run(2000, 0.2, 300, max(400 // scale, 10), seed=128200, label="p=0.2 robustness")


if __name__ == "__main__":
    main()

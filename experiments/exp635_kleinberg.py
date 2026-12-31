#!/usr/bin/env python3
"""exp635: Kleinberg navigability at finite size.

L x L torus, source opposite the target (Manhattan distance L).
Each node has q long-range contacts chosen with probability
proportional to d^-alpha (torus Manhattan distance, self excluded).
Greedy routing: move to the neighbour (4 local + q contacts) closest
to the target. Alternative mechanism: alpha=0 (uniform contacts,
Watts-Strogatz-like shortcuts). Robustness: q=4 at alpha=2.
Contacts are generated on demand and cached within a trial, which is
equivalent to a fresh graph per trial for the visited nodes.
"""
import bisect
import random
import statistics
import sys


def circ(a, L):
    a %= L
    return a if a <= L - a else L - a


def dist(x, y, tx, ty, L):
    return circ(x - tx, L) + circ(y - ty, L)


def make_sampler(L, alpha):
    """CDF over offsets (dx, dy) with weight circ-Manhattan^-alpha."""
    offsets = []
    cdf = []
    total = 0.0
    for dx in range(L):
        cx = circ(dx, L)
        for dy in range(L):
            d = cx + circ(dy, L)
            if d == 0:
                continue
            total += d ** (-alpha) if alpha else 1.0
            offsets.append((dx, dy))
            cdf.append(total)
    return offsets, cdf, total


def route(L, sampler, rng, q=1, tx=None, ty=None):
    offsets, cdf, total = sampler
    if tx is None:
        tx, ty = L // 2, L // 2
    x, y = 0, 0
    cache = {}
    steps = 0
    while (x, y) != (tx, ty):
        if (x, y) not in cache:
            contacts = []
            for _ in range(q):
                u = rng.random() * total
                dx, dy = offsets[bisect.bisect_left(cdf, u)]
                contacts.append(((x + dx) % L, (y + dy) % L))
            cache[(x, y)] = contacts
        cand = [((x + 1) % L, y), ((x - 1) % L, y),
                (x, (y + 1) % L), (x, (y - 1) % L)] + cache[(x, y)]
        x, y = min(cand, key=lambda p: dist(p[0], p[1], tx, ty, L))
        steps += 1
        if steps > 10 * L:
            raise RuntimeError("routing did not converge")
    return steps


def condition(L, alpha, reps, q=1, seed0=1000):
    sampler = make_sampler(L, alpha)
    rng = random.Random(seed0)
    vals = [route(L, sampler, rng, q=q) for _ in range(reps)]
    mean = statistics.fmean(vals)
    sd = statistics.pstdev(vals)
    return {
        "L": L, "alpha": alpha, "q": q, "reps": reps,
        "mean": mean, "median": statistics.median(vals),
        "sd": sd, "se": sd / reps ** 0.5,
        "p90": sorted(vals)[int(0.9 * reps)],
        "max": max(vals),
    }


def main():
    L = 128
    reps = 3000
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        L, reps = 32, 200
    print(f"exp635 Kleinberg L={L} reps={reps} source opposite target")
    # control: no contacts -> exactly L steps (local moves only, q=0 sampler unused)
    sampler = make_sampler(L, 2.0)
    rng = random.Random(1)
    ctrl = [route(L, sampler, rng, q=0) for _ in range(5)]
    print(f"control q=0 steps={ctrl} mean={statistics.fmean(ctrl):.1f}")
    results = {}
    for alpha in [0, 0.5, 1, 1.5, 2, 2.5, 3, 4]:
        r = condition(L, alpha, reps, seed0=1000 + int(alpha * 10))
        results[alpha] = r
        print(f"alpha={alpha}: mean={r['mean']:.2f} se={r['se']:.2f} "
              f"median={r['median']:.1f} sd={r['sd']:.2f} p90={r['p90']} max={r['max']}")
    best = min(results, key=lambda a: results[a]["mean"])
    print(f"best alpha={best} mean={results[best]['mean']:.2f}")
    print(f"ratio alpha0/alpha2={results[0]['mean'] / results[2]['mean']:.3f}")
    print(f"alpha2 mean/median={results[2]['mean'] / results[2]['median']:.3f}")
    r_q4 = condition(L, 2.0, reps, q=4, seed0=2000)
    print(f"robustness alpha=2 q=4: mean={r_q4['mean']:.2f} se={r_q4['se']:.2f} "
          f"median={r_q4['median']:.1f} ratio_q4_q1={r_q4['mean'] / results[2]['mean']:.3f}")
    r_seed = condition(L, 2.0, reps, seed0=9999)
    print(f"independent seed alpha=2: mean={r_seed['mean']:.2f} se={r_seed['se']:.2f}")


if __name__ == "__main__":
    main()

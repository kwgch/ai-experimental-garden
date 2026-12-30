#!/usr/bin/env python3
"""exp592 follow-up: cuckoo failure transition scaling and 3-choice jump.

2-choice: P_fail(alpha) for N=1000/4000/16000 slots; alpha50 should stay
near 0.5 while the transition narrows. 3-choice (3 tables): failure =
no matching covering all items (Kuhn), threshold expected near 0.82 of
slots vs 0.5 for 2-choice. Chain tail p99/mean at alpha=0.45.
"""
import argparse
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp591_cuckoo import components, insert_all  # noqa: E402


def p_fail_2choice(alpha, nverts, reps, rng):
    m, n = nverts // 2, round(alpha * nverts)
    fails = 0
    for _ in range(reps):
        edges = [(rng.randrange(m), m + rng.randrange(m)) for _ in range(n)]
        if any(e > s for s, e in components(edges, nverts)):
            fails += 1
    return fails / reps


def alpha50(alphas, ps):
    for a0, a1, p0, p1 in zip(alphas, alphas[1:], ps, ps[1:]):
        if p0 <= 0.5 <= p1 and p1 > p0:
            return a0 + (a1 - a0) * (0.5 - p0) / (p1 - p0)
    return float("nan")


def matching_size(adj, nslots):
    """Kuhn maximum bipartite matching, items -> slots."""
    match_slot = [-1] * nslots

    def try_augment(i, seen):
        for s in adj[i]:
            if seen[s]:
                continue
            seen[s] = True
            if match_slot[s] == -1 or try_augment(match_slot[s], seen):
                match_slot[s] = i
                return True
        return False

    sys.setrecursionlimit(100000)
    return sum(try_augment(i, [False] * nslots) for i in range(len(adj)))


def p_fail_3choice(alpha, m, reps, rng):
    nslots, n = 3 * m, round(alpha * 3 * m)
    fails = 0
    for _ in range(reps):
        adj = [[rng.randrange(m), m + rng.randrange(m),
                2 * m + rng.randrange(m)] for _ in range(n)]
        if matching_size(adj, nslots) < n:
            fails += 1
    return fails / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    alphas = [0.44, 0.46, 0.48, 0.50, 0.52, 0.54]
    for nverts, reps in ((1000, 400), (4000, 200), (16000, 60)):
        if args.smoke:
            reps = 8
        rng = random.Random(592000 + nverts)
        ps = [p_fail_2choice(a, nverts, reps, rng) for a in alphas]
        print(f"N={nverts} reps={reps} " +
              " ".join(f"a{a}:{p:.3f}" for a, p in zip(alphas, ps)) +
              f" alpha50={alpha50(alphas, ps):.4f}")
    rng = random.Random(592555)
    p55 = p_fail_2choice(0.55, 4000, 8 if args.smoke else 200, rng)
    print(f"N=4000 alpha0.55 P_fail={p55:.3f}")
    for alpha in (0.65, 0.70, 0.78, 0.85):
        reps = 4 if args.smoke else 60
        p = p_fail_3choice(alpha, 1000, reps, random.Random(592700 + int(alpha * 100)))
        print(f"3choice alpha={alpha} reps={reps} P_fail={p:.3f} "
              f"(SE {math.sqrt(p*(1-p)/reps):.3f})")
    # chain tail at alpha 0.45
    rng = random.Random(592999)
    m, tail = 2000, []
    for _ in range(10 if args.smoke else 200):
        edges = [(rng.randrange(m), m + rng.randrange(m))
                 for _ in range(round(0.45 * 2 * m))]
        chains, _ = insert_all(edges, 2 * m)
        tail += [c for c in chains[int(0.9 * len(edges)):] if c >= 0]
    tail.sort()
    mean = statistics.mean(tail)
    print(f"chain alpha0.45 n={len(tail)} mean={mean:.3f} "
          f"median={statistics.median(tail):.0f} "
          f"p99={tail[int(0.99*len(tail))]} max={tail[-1]} "
          f"p99/mean={tail[int(0.99*len(tail))]/mean:.2f}")


if __name__ == "__main__":
    main()

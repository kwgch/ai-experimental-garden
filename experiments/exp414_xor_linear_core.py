#!/usr/bin/env python3
"""exp414 (follow-up, Uncertainty413): xor filter peeling threshold
c~1.23 is an algorithm threshold, not a solvability threshold --
Gaussian elimination on the residual core constructs filters at
c=1.15-1.20 where peeling always fails, and the true crossing is
where core equations = core variables (c~1.09).

Equations f[h1]^f[h2]^f[h3]=fp (8-bit).  Peel degree-1 variables;
on the residual core run GF(2) Gaussian elimination with the
random 8-bit rhs: consistent iff no zero row with nonzero rhs.
Nullity d = core_eq - rank; P(consistent) ~ 2^(-8d).
Pilot (n2000 reps8): c1.02 peeled0.228 core1545eq/1454var
nullity73-103; c1.05 nullity39-61; c1.10 nullity mostly 0
(P~0.75); c1.15/1.20 nullity all 0 despite peeled0.395/0.503;
2-hash c2.0 peeled0.994 but nullity1-3 (P~0.001), c2.3 P~0.626.
Alternative mechanism: peeling failure = construction failure at
any c<1.23 (exp411 reading).  Centre check: n, c, reps explicit;
peeled fraction mean/sd, nullity mean, solve rate; elimination
row-xor count as construction cost.
"""
import os
import random
from collections import deque
from statistics import mean, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def attempt(n, c, h, rng):
    m = int(round(c * n))
    eqs = []
    for _ in range(n):
        vs = set()
        while len(vs) < h:
            vs.add(rng.randrange(m))
        eqs.append(tuple(sorted(vs)))
    rhs = [rng.randrange(256) for _ in range(n)]
    deg = [0] * m
    adj = [[] for _ in range(m)]
    for i, vs in enumerate(eqs):
        for v in vs:
            deg[v] += 1
            adj[v].append(i)
    alive = [True] * n
    q = deque(v for v in range(m) if deg[v] == 1)
    peeled = 0
    while q:
        v = q.popleft()
        if deg[v] != 1:
            continue
        for i in adj[v]:
            if alive[i]:
                alive[i] = False
                peeled += 1
                for u in eqs[i]:
                    deg[u] -= 1
                    if deg[u] == 1:
                        q.append(u)
                break
    core = [i for i in range(n) if alive[i]]
    core_vars = sorted({v for i in core for v in eqs[i]})
    idx = {v: j for j, v in enumerate(core_vars)}
    piv = {}
    rank = 0
    xors = 0
    consistent = True
    for i in core:
        x = 0
        for v in eqs[i]:
            x |= 1 << idx[v]
        b = rhs[i]
        while x:
            p = x.bit_length() - 1
            if p in piv:
                px, pb = piv[p]
                x ^= px
                b ^= pb
                xors += 1
            else:
                piv[p] = (x, b)
                rank += 1
                break
        else:
            if b:
                consistent = False
    return {
        "peeled_frac": peeled / n,
        "peel_success": peeled == n,
        "core_eq": len(core),
        "core_vars": len(core_vars),
        "nullity": len(core) - rank,
        "consistent": consistent,
        "xors": xors,
    }


def condition(n, c, h, reps, seed0):
    rows = [attempt(n, c, h, random.Random(seed0 + r))
            for r in range(reps)]
    pf = [r["peeled_frac"] for r in rows]
    print(f"h{h} n{n} c{c}: peeled={mean(pf):.3f}(sd{pstdev(pf):.3f}) "
          f"peel_succ={mean([r['peel_success'] for r in rows]):.3f} "
          f"core_eq={mean([r['core_eq'] for r in rows]):.0f} "
          f"core_vars={mean([r['core_vars'] for r in rows]):.0f} "
          f"nullity_mean={mean([r['nullity'] for r in rows]):.2f} "
          f"solve_rate={mean([r['consistent'] for r in rows]):.3f} "
          f"xors_mean={mean([r['xors'] for r in rows]):.0f}", flush=True)
    return rows


def main():
    reps = max(2, int(16 * SCALE)) if SCALE < 1 else 16
    n = max(200, int(2000 * SCALE)) if SCALE < 1 else 2000
    for c in (1.02, 1.05, 1.08, 1.10, 1.12, 1.15, 1.20):
        condition(n, c, 3, reps, 41400 + int(c * 100))
    for c in (2.0, 2.3):
        condition(n, c, 2, reps, 41600 + int(c * 100))
    n2 = max(400, int(8000 * SCALE)) if SCALE < 1 else 8000
    reps2 = max(2, int(6 * SCALE)) if SCALE < 1 else 6
    for c in (1.08, 1.15):
        condition(n2, c, 3, reps2, 41800 + int(c * 100))


if __name__ == "__main__":
    main()

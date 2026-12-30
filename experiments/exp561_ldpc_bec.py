#!/usr/bin/env python3
"""exp561: (3,6) LDPC on BEC, peeling vs density evolution vs ML (GE)."""
import random
import statistics
import sys
from collections import deque


def de_threshold(dv, dc):
    best = 9.0
    for i in range(1, 200000):
        x = i / 200000
        r = x / (1 - (1 - x) ** (dc - 1)) ** (dv - 1)
        if r < best:
            best = r
    return best


def de_residual(eps, dv, dc):
    x = eps
    for _ in range(20000):
        x = eps * (1 - (1 - x) ** (dc - 1)) ** (dv - 1)
    return eps * (1 - (1 - x) ** (dc - 1)) ** dv  # all dv check msgs erased


def build_regular(n, dv, dc, rng):
    m = n * dv // dc
    sockets = [c for c in range(m) for _ in range(dc)]
    rng.shuffle(sockets)
    var_checks = [sockets[i * dv:(i + 1) * dv] for i in range(n)]
    check_vars = [[] for _ in range(m)]
    for v, cs in enumerate(var_checks):
        for c in cs:
            check_vars[c].append(v)
    return var_checks, check_vars


def build_poisson_check(n, dv, mean_dc, rng):
    m = int(n * dv / mean_dc)
    var_checks = [[rng.randrange(m) for _ in range(dv)] for _ in range(n)]
    check_vars = [[] for _ in range(m)]
    for v, cs in enumerate(var_checks):
        for c in cs:
            check_vars[c].append(v)
    return var_checks, check_vars


def peeling_residual_count(var_checks, check_vars, unknown):
    """unknown: list[bool] mutated to remaining-unknown. Returns count left."""
    deg = [0] * len(check_vars)
    for c, vs in enumerate(check_vars):
        deg[c] = sum(1 for v in vs if unknown[v])
    q = deque(c for c in range(len(check_vars)) if deg[c] == 1)
    inq = [deg[c] == 1 for c in range(len(check_vars))]
    left = sum(unknown)
    while q:
        c = q.popleft()
        inq[c] = False
        if deg[c] != 1:
            continue
        target = -1
        for v in check_vars[c]:
            if unknown[v]:
                target = v
                break
        if target < 0:
            continue
        unknown[target] = False
        left -= 1
        for c2 in var_checks[target]:
            deg[c2] -= 1
            if deg[c2] == 1 and not inq[c2]:
                q.append(c2)
                inq[c2] = True
    return left


def ge_solvable(check_vars, erased):
    idx = {v: i for i, v in enumerate(erased)}
    basis = {}
    for vs in check_vars:
        mask = 0
        for v in vs:
            if v in idx:
                mask ^= 1 << idx[v]
        while mask:
            hb = mask.bit_length() - 1
            if hb in basis:
                mask ^= basis[hb]
            else:
                basis[hb] = mask
                break
    return len(basis) == len(erased)


def sweep(builder, n, eps_grid, trials, seed):
    rng = random.Random(seed)
    rows = []
    for eps in eps_grid:
        res = []
        for _ in range(trials):
            var_checks, check_vars = builder(rng)
            unknown = [rng.random() < eps for _ in range(n)]
            left = peeling_residual_count(var_checks, check_vars, unknown)
            res.append(left / n)
        succ = sum(1 for r in res if r < 0.001) / trials
        rows.append((eps, succ, statistics.mean(res), statistics.median(res)))
        print(f"eps={eps:.3f} succ={succ:.3f} resid_mean={rows[-1][2]:.4f} "
              f"resid_median={rows[-1][3]:.4f}", flush=True)
    return rows


def midpoint(rows):
    for (e1, s1, *_), (e2, s2, *_) in zip(rows, rows[1:]):
        if s1 >= 0.5 >= s2 and s1 > s2:
            return e1 + (e2 - e1) * (s1 - 0.5) / (s1 - s2)
    return float("nan")


def main():
    smoke = "--smoke" in sys.argv
    n = 2000 if smoke else 20000
    trials = 6 if smoke else 60
    print(f"DE threshold (3,6) = {de_threshold(3, 6):.5f}")
    print(f"DE residual eps0.46 = {de_residual(0.46, 3, 6):.4f}")
    print("== regular (3,6) ==")
    rows = sweep(lambda rng: build_regular(n, 3, 6, rng), n,
                 [0.38, 0.40, 0.41, 0.42, 0.425, 0.43, 0.435, 0.44, 0.46, 0.48],
                 trials, seed=561)
    print(f"midpoint_regular = {midpoint(rows):.4f}")
    print("== poisson-check variant ==")
    rows_p = sweep(lambda rng: build_poisson_check(n, 3, 6, rng), n,
                   [0.38, 0.40, 0.405, 0.41, 0.415, 0.42, 0.44],
                   trials, seed=1561)
    print(f"midpoint_poisson = {midpoint(rows_p):.4f}")
    print("== GE alternative n=400 eps=0.46 ==")
    rng = random.Random(2561)
    t_ge = 30 if smoke else 300
    ge_ok = peel_ok = 0
    for _ in range(t_ge):
        var_checks, check_vars = build_regular(400, 3, 6, rng)
        unknown = [rng.random() < 0.46 for _ in range(400)]
        erased = [v for v in range(400) if unknown[v]]
        if ge_solvable(check_vars, erased):
            ge_ok += 1
        left = peeling_residual_count(var_checks, check_vars, list(unknown))
        if left / 400 < 0.001:
            peel_ok += 1
    print(f"GE success {ge_ok}/{t_ge} = {ge_ok/t_ge:.3f}  "
          f"peeling success {peel_ok}/{t_ge} = {peel_ok/t_ge:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""exp562: regular LDPC family (2,4)/(4,8)/(5,10) BEC peeling thresholds."""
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


def peeling_residual_count(var_checks, check_vars, unknown):
    deg = [sum(1 for v in vs if unknown[v]) for vs in check_vars]
    q = deque(c for c in range(len(check_vars)) if deg[c] == 1)
    inq = [d == 1 for d in deg]
    left = sum(unknown)
    while q:
        c = q.popleft()
        inq[c] = False
        if deg[c] != 1:
            continue
        target = next((v for v in check_vars[c] if unknown[v]), -1)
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


def midpoint(rows):
    for (e1, s1, *_), (e2, s2, *_) in zip(rows, rows[1:]):
        if s1 >= 0.5 >= s2 and s1 > s2:
            return e1 + (e2 - e1) * (s1 - 0.5) / (s1 - s2)
    return float("nan")


GRIDS = {
    (2, 4): [0.30, 0.32, 0.33, 0.335, 0.34, 0.35, 0.36, 0.39, 0.44],
    (4, 8): [0.34, 0.36, 0.375, 0.38, 0.385, 0.39, 0.40, 0.44],
    (5, 10): [0.30, 0.32, 0.335, 0.34, 0.345, 0.35, 0.36, 0.44],
}


def main():
    smoke = "--smoke" in sys.argv
    n = 2000 if smoke else 20000
    trials = 6 if smoke else 60
    for (dv, dc), grid in GRIDS.items():
        print(f"== ({dv},{dc}) DE thr={de_threshold(dv, dc):.5f} "
              f"DE resid@0.36={de_residual(0.36, dv, dc):.4f} "
              f"@0.44={de_residual(0.44, dv, dc):.4f} ==")
        rng = random.Random(562 + dv)
        rows = []
        for eps in grid:
            res = []
            for _ in range(trials):
                var_checks, check_vars = build_regular(n, dv, dc, rng)
                unknown = [rng.random() < eps for _ in range(n)]
                res.append(peeling_residual_count(var_checks, check_vars, unknown) / n)
            succ = sum(1 for r in res if r < 0.001) / trials
            rows.append((eps, succ, statistics.mean(res), statistics.median(res)))
            print(f"({dv},{dc}) eps={eps:.3f} succ={succ:.3f} "
                  f"resid_mean={rows[-1][2]:.4f} resid_median={rows[-1][3]:.4f}",
                  flush=True)
        print(f"midpoint_({dv},{dc}) = {midpoint(rows):.4f}")


if __name__ == "__main__":
    main()

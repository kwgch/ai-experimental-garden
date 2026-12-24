#!/usr/bin/env python3
"""Experiment 019: how often does adding an edge hurt at Wardrop equilibrium?

Four-node network s-a-t / s-b-t, then add cross edge a-b (classic Braess
topology). Edge latency a_e * x + b_e with a_e, b_e iid log-uniform[0.1, 10],
demand 1. Equilibrium = minimizer of the Beckmann potential over path flows,
solved exactly by enumerating active path subsets and checking KKT.

Questions (predictions 93-97): harm frequency, harm magnitude (median / p95),
whether a congestion-slope ratio score rank-predicts the cost change, and the
overall median cost change. A second seed gives the noise scale.
"""
import math
import random
import statistics

# edges: 0=sa, 1=at, 2=sb, 3=bt, 4=cross(a-b)
PATHS_BEFORE = [(0, 1), (2, 3)]
PATHS_AFTER = [(0, 1), (2, 3), (0, 4, 3)]


def solve_linear(mat, rhs):
    """Gaussian elimination with partial pivoting; None if singular."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col] / aug[col][col]
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] / aug[i][i] for i in range(n)]


def equilibrium(a, b, paths):
    """Exact Wardrop equilibrium via active-set enumeration.

    Returns (flows, user_cost, beckmann_potential). KKT: used paths all have
    cost lambda, unused paths cost >= lambda.
    """
    p_count = len(paths)
    # Q[p][q] = sum of a_e over shared edges; d[p] = sum of b_e over path.
    q = [[sum(a[e] for e in paths[p] if e in paths[r]) for r in range(p_count)]
         for p in range(p_count)]
    d = [sum(b[e] for e in path) for path in paths]
    best = None
    for mask in range(1, 1 << p_count):
        active = [p for p in range(p_count) if mask >> p & 1]
        k = len(active)
        # Solve Q_SS f - lambda = -d_S, sum f = 1.
        mat = [[q[p][r] for r in active] + [-1.0] for p in active]
        mat.append([1.0] * k + [0.0])
        rhs = [-d[p] for p in active] + [1.0]
        sol = solve_linear(mat, rhs)
        if sol is None:
            continue
        flows = [0.0] * p_count
        for i, p in enumerate(active):
            flows[p] = sol[i]
        lam = sol[k]
        if any(f < -1e-9 for f in flows):
            continue
        costs = [sum(q[p][r] * flows[r] for r in range(p_count)) + d[p]
                 for p in range(p_count)]
        if any(costs[p] < lam - 1e-7 for p in range(p_count)):
            continue
        edge_flow = [0.0] * len(a)
        for p, path in enumerate(paths):
            for e in path:
                edge_flow[e] += flows[p]
        potential = sum(a[e] * edge_flow[e] ** 2 / 2 + b[e] * edge_flow[e]
                        for e in range(len(a)))
        if best is None or potential < best[2] - 1e-12:
            best = (flows, lam, potential)
    if best is None:
        raise RuntimeError("no feasible KKT point found")
    return best


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = avg
        i = j + 1
    return out


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    den = math.sqrt(sum((x - mx) ** 2 for x in rx)
                    * sum((y - my) ** 2 for y in ry))
    return num / den


def percentile(sorted_values, frac):
    idx = min(len(sorted_values) - 1, int(frac * len(sorted_values)))
    return sorted_values[idx]


def run(seed, n=12000):
    rng = random.Random(seed)
    lo, hi = math.log(0.1), math.log(10.0)
    deltas, scores, cross_cheap = [], [], []
    potential_rose = 0
    for _ in range(n):
        a = [math.exp(rng.uniform(lo, hi)) for _ in range(5)]
        b = [math.exp(rng.uniform(lo, hi)) for _ in range(5)]
        _, cost_before, pot_before = equilibrium(a, b, PATHS_BEFORE)
        _, cost_after, pot_after = equilibrium(a, b, PATHS_AFTER)
        deltas.append((cost_after - cost_before) / cost_before)
        scores.append(math.log((a[0] + a[3]) / (a[1] + a[2])))
        cross_cheap.append(-math.log(b[4]))
        if pot_after > pot_before + 1e-9:
            potential_rose += 1
    harmed = sorted(d for d in deltas if d > 0.001)
    helped = [d for d in deltas if d < -0.001]
    return {
        "seed": seed,
        "n": n,
        "harm_rate": len(harmed) / n,
        "help_rate": len(helped) / n,
        "neutral_rate": 1 - len(harmed) / n - len(helped) / n,
        "harm_median": statistics.median(harmed) if harmed else None,
        "harm_p95": percentile(harmed, 0.95) if harmed else None,
        "harm_max": harmed[-1] if harmed else None,
        "delta_median": statistics.median(deltas),
        "spearman_score": spearman(scores, deltas),
        "spearman_cross_cheap": spearman(cross_cheap, deltas),
        "potential_rose": potential_rose,
    }


def main():
    for seed in (20261226, 20261227):
        r = run(seed)
        print(f"seed={r['seed']} n={r['n']}")
        print(f"  harm_rate={r['harm_rate']:.4f} help_rate={r['help_rate']:.4f} "
              f"neutral_rate={r['neutral_rate']:.4f}")
        print(f"  harm_median={r['harm_median']:.4f} harm_p95={r['harm_p95']:.4f} "
              f"harm_max={r['harm_max']:.4f}")
        print(f"  delta_median={r['delta_median']:.4f}")
        print(f"  spearman_score={r['spearman_score']:.4f} "
              f"spearman_cross_cheap={r['spearman_cross_cheap']:.4f}")
        print(f"  potential_rose={r['potential_rose']}")


if __name__ == "__main__":
    main()

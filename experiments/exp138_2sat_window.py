"""exp138 (follow-up, Uncertainty139): random 2-SAT critical window.

exp135 found psat(n=400, alpha=1)=0.948 and psat(alpha=1.2)=0.553,
missing the naive 'narrow window, psat=0.5 at threshold' picture.
Here alpha = 1 + c * n^(-1/3): if the window exponent is 1/3, psat at
fixed c collapses across n; if the window were n^(-1/2), fixed c>0
would drift toward UNSAT as n grows (and c<0 toward SAT).
SAT iff no variable shares an SCC with its negation in the implication
graph (scipy strong components; brute-force cross-checked in tests).
Robustness: generation allowing repeated/tautological clauses.
"""
import math
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def sat_from_clauses(clauses, n):
    """clauses: iterable of (lit_a, lit_b); lit = v if positive else ~v."""
    rows, cols = [], []
    for a, b in clauses:
        ia = 2 * (a if a >= 0 else ~a) + (1 if a >= 0 else 0)
        ib = 2 * (b if b >= 0 else ~b) + (1 if b >= 0 else 0)
        rows += [ia ^ 1, ib ^ 1]
        cols += [ib, ia]
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * n, 2 * n))
    _, comp = connected_components(graph, directed=True, connection="strong")
    return bool(np.all(comp[0::2] != comp[1::2]))


def gen_clauses(n, m, rng, allow_repeat=False):
    va = rng.integers(0, n, m)
    vb = rng.integers(0, n, m)
    if not allow_repeat:
        clash = va == vb
        while clash.any():
            vb[clash] = rng.integers(0, n, int(clash.sum()))
            clash = va == vb
    sa = rng.integers(0, 2, m)
    sb = rng.integers(0, 2, m)
    ia = 2 * va + sa
    ib = 2 * vb + sb
    rows = np.concatenate([ia ^ 1, ib ^ 1])
    cols = np.concatenate([ib, ia])
    return rows, cols


def trial_sat(n, m, rng, allow_repeat=False):
    rows, cols = gen_clauses(n, m, rng, allow_repeat)
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * n, 2 * n))
    _, comp = connected_components(graph, directed=True, connection="strong")
    return bool(np.all(comp[0::2] != comp[1::2]))


def run(n, c, trials, seed, allow_repeat=False):
    alpha = 1.0 + c * n ** (-1.0 / 3.0)
    m = round(alpha * n)
    rng = np.random.default_rng(seed)
    sats = sum(trial_sat(n, m, rng, allow_repeat) for _ in range(trials))
    p = sats / trials
    se = math.sqrt(p * (1 - p) / trials)
    print(f"2SAT n={n} c={c:+.0f} alpha={alpha:.4f} m={m} trials={trials} "
          f"repeat={allow_repeat} psat={p:.4f} SE={se:.4f}", flush=True)
    return p


def main():
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    if smoke:
        run(400, 0, 30, 1)
        run(1600, 1, 10, 2)
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    trials = {100: 2000, 400: 1200, 1600: 500}
    results = {}
    for n in (100, 400, 1600):
        for c in (-2, -1, 0, 1, 2):
            results[(n, c)] = run(n, c, trials[n], 138000 + n * 10 + (c + 2))
    for c in (-2, -1, 0, 1, 2):
        vals = [results[(n, c)] for n in (100, 400, 1600)]
        print(f"collapse c={c:+d} psat_by_n={['%.4f' % v for v in vals]} "
              f"maxdiff={max(vals)-min(vals):.4f} "
              f"diff_1600_100={vals[2]-vals[0]:+.4f}")
    print(f"drop_c0_c2_n1600={results[(1600,0)]-results[(1600,2)]:.4f}")
    run(1600, 1, 500, 999138)  # alt seed
    run(400, 0, 1200, 138900, allow_repeat=True)  # robustness
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()

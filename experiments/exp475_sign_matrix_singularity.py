#!/usr/bin/env python3
"""exp475: singularity probability of random +-1 matrices.

Asymptotic dominant event: an equal/opposite pair of rows or columns,
expected count 2*n*(n-1)*2^-n. At reachable n, sparse signed
dependencies with support k=4,6,8 have larger expected counts, so the
ratio R_n = P_n / (2n(n-1)2^-n) should exceed 1 substantially and
bulge at intermediate n before decaying to 1.

Method: exact enumeration n=3,4 (Bareiss determinant); Monte Carlo
n=8,10,12,14 via batched float determinant, validated against exact
Bareiss on a subsample; singular matrices classified by whether they
carry a pair dependency, a k=4 signed dependency, or neither.
Robustness: {0,1} Bernoulli entries at n=10.
"""
import itertools
import math

import numpy as np


def bareiss_det(m):
    """Exact integer determinant (fraction-free Gaussian elimination)."""
    a = [list(map(int, row)) for row in m]
    n = len(a)
    sign = 1
    prev = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            piv = next((i for i in range(k + 1, n) if a[i][k] != 0), None)
            if piv is None:
                return 0
            a[k], a[piv] = a[piv], a[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) // prev
        prev = a[k][k]
        for i in range(k + 1, n):
            a[i][k] = 0
    return sign * a[n - 1][n - 1]


def exact_p(n):
    sing = 0
    total = 1 << (n * n)
    for bits in range(total):
        m = [[1 if (bits >> (i * n + j)) & 1 else -1 for j in range(n)]
             for i in range(n)]
        if bareiss_det(m) == 0:
            sing += 1
    return sing / total


def mc_singular_mask(rng, n, trials, values=(-1, 1), probs=None):
    """Return (singular bool array, matrices kept only if small)."""
    out = np.empty(trials, dtype=bool)
    chunk = 4000
    done = 0
    while done < trials:
        t = min(chunk, trials - done)
        if probs is None:
            mats = rng.choice(np.array(values, dtype=float), size=(t, n, n))
        else:
            mats = rng.choice(np.array(values, dtype=float), size=(t, n, n),
                              p=probs)
        dets = np.linalg.det(mats)
        out[done:done + t] = np.abs(dets) < 0.5
        done += t
    return out


def validate_float_det(rng, n, trials=300):
    """Disagreements between float det<0.5 and exact Bareiss."""
    mats = rng.choice(np.array([-1, 1]), size=(trials, n, n))
    dets = np.linalg.det(mats.astype(float))
    bad = 0
    for t in range(trials):
        exact = bareiss_det(mats[t].tolist()) == 0
        if exact != (abs(dets[t]) < 0.5):
            bad += 1
    return bad


def has_pair_dep(m):
    n = len(m)
    rows = [tuple(r) for r in m]
    cols = [tuple(m[i][j] for i in range(n)) for j in range(n)]
    for vecs in (rows, cols):
        seen = set()
        for v in vecs:
            neg = tuple(-x for x in v)
            if v in seen or neg in seen:
                return True
            seen.add(v)
    return False


def has_k4_dep(m):
    """Signed 4-term dependency, all coefficient patterns up to flip:
    2-2: a+b=c+d; 4-0: a+b=-(c+d); 3-1: a+b=d-c. So check collisions
    between disjoint pair sums, pair sums vs negated sums, and pair
    sums vs ordered pair differences."""
    n = len(m)
    rows = [tuple(r) for r in m]
    cols = [tuple(m[i][j] for i in range(n)) for j in range(n)]
    for vecs in (rows, cols):
        sums, diffs = {}, {}
        for i, j in itertools.combinations(range(n), 2):
            s = tuple(x + y for x, y in zip(vecs[i], vecs[j]))
            sums.setdefault(s, []).append((i, j))
            for a, b in ((i, j), (j, i)):
                d = tuple(x - y for x, y in zip(vecs[a], vecs[b]))
                diffs.setdefault(d, []).append((a, b))
        for s, pairs in sums.items():
            for other in (sums.get(s, ()), sums.get(tuple(-x for x in s), ()),
                          diffs.get(s, ())):
                for (a, b) in pairs:
                    for (c, d) in other:
                        if len({a, b, c, d}) == 4:
                            return True
    return False


def classify(rng, n, trials):
    """Among singular matrices: pair / k4-only / neither fractions."""
    counts = {"sing": 0, "pair": 0, "k4only": 0, "neither": 0}
    chunk = 4000
    done = 0
    while done < trials:
        t = min(chunk, trials - done)
        mats = rng.choice(np.array([-1, 1]), size=(t, n, n))
        dets = np.linalg.det(mats.astype(float))
        for i in np.nonzero(np.abs(dets) < 0.5)[0]:
            counts["sing"] += 1
            m = mats[i].tolist()
            if has_pair_dep(m):
                counts["pair"] += 1
            elif has_k4_dep(m):
                counts["k4only"] += 1
            else:
                counts["neither"] += 1
        done += t
    return counts


def sparse_expected(n):
    """Expected counts of +-1-coefficient sparse dependencies (rows+cols)."""
    out = {}
    for k in range(2, n + 1, 2):
        pz = math.comb(k, k // 2) / 2 ** k
        out[k] = 2 * math.comb(n, k) * 2 ** (k - 1) * pz ** n
    return out


def main():
    rng = np.random.default_rng(475)
    for n in (3, 4):
        print(f"exact n={n} P={exact_p(n):.4f}")
    for n, trials in ((8, 40000), (10, 40000), (12, 40000), (14, 60000)):
        mask = mc_singular_mask(rng, n, trials)
        p = mask.mean()
        se = math.sqrt(p * (1 - p) / trials)
        base = 2 * n * (n - 1) / 2 ** n
        sp = sparse_expected(n)
        print(f"n={n} trials={trials} P={p:.4f} se={se:.4f} "
              f"pair_base={base:.4f} R={p / base:.2f} "
              f"sparse_exp=" + ",".join(f"k{k}:{v:.4f}" for k, v in sp.items()))
    print(f"float-vs-exact disagreements n=12 (300 trials): "
          f"{validate_float_det(rng, 12)}")
    c = classify(rng, 12, 40000)
    s = c["sing"]
    print(f"classify n=12 singular={s} pair={c['pair'] / s:.3f} "
          f"k4only={c['k4only'] / s:.3f} neither={c['neither'] / s:.3f}")
    mask = mc_singular_mask(rng, 10, 40000, values=(0, 1))
    print(f"bernoulli01 n=10 P={mask.mean():.4f} "
          f"se={math.sqrt(mask.mean() * (1 - mask.mean()) / 40000):.4f}")


if __name__ == "__main__":
    main()

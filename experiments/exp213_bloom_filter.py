"""exp213: Bloom filter false positives vs independence formula.
Centre check: m bits, n inserted, kn hash writes; occupancy f is a
fraction of m bits, FP is a bounded indicator mean over non-member
queries, SE across independent filters. No heavy tail.
Alternatives: (i) linear occupancy f=kn/m, (ii) more hashes always
better (FP monotone in k), (iii) double hashing far from independent.
Robustness: m/n=4 and 16; identical-hash collapse control.
"""
import math
import sys

import numpy as np


def hashes(rng, count, k, m, mode):
    if mode == "independent":
        return rng.integers(0, m, size=(count, k))
    if mode == "double":
        h1 = rng.integers(0, m, size=(count, 1))
        h2 = rng.integers(0, m // 2, size=(count, 1)) * 2 + 1  # odd step
        return (h1 + h2 * np.arange(k)[None, :]) % m
    if mode == "identical":
        return np.repeat(rng.integers(0, m, size=(count, 1)), k, axis=1)
    raise ValueError(mode)


def trial(m, n, k, queries, rng, mode="independent"):
    bits = np.zeros(m, dtype=bool)
    ins = hashes(rng, n, k, m, mode)
    bits[ins.ravel()] = True
    occupancy = bits.mean()
    q = hashes(rng, queries, k, m, mode)
    fp = bits[q].all(axis=1).mean()
    # members must always be found (no false negatives)
    member_found = bits[ins].all(axis=1).mean()
    return occupancy, fp, member_found


def run_config(m, n, k, trials, queries, seed, mode="independent"):
    rng = np.random.default_rng(seed)
    occ, fps, mem = [], [], []
    for _ in range(trials):
        o, f, mf = trial(m, n, k, queries, rng, mode)
        occ.append(o); fps.append(f); mem.append(mf)
    occ, fps = np.array(occ), np.array(fps)
    f_theory = 1 - math.exp(-k * n / m)
    print(f"m={m} n={n} k={k} mode={mode}: occupancy={occ.mean():.4f} "
          f"(theory {f_theory:.4f}) FP={fps.mean():.6f} "
          f"(filterSE {fps.std(ddof=1)/math.sqrt(trials):.6f}, "
          f"theory {f_theory**k:.6f}, median {np.median(fps):.6f}) "
          f"member_found={np.mean(mem):.4f}")
    return occ.mean(), fps.mean(), fps.std(ddof=1) / math.sqrt(trials)


def main():
    smoke = "--smoke" in sys.argv
    trials = 4 if smoke else 40
    queries = 2000 if smoke else 20000
    print(f"exp213 Bloom trials={trials} queries/filter={queries}")
    fps = {}
    for k in range(1, 13):
        _, fp, _ = run_config(8192, 1000, k, trials, queries, seed=1000 + k)
        fps[k] = fp
    print(f"argmin k = {min(fps, key=fps.get)}")
    print(f"FP(k12)/FP(k6) = {fps[12]/fps[6]:.4f}")
    # second seed headline
    run_config(8192, 1000, 6, trials, queries, seed=777)
    # double / identical hash controls
    _, fp_double, _ = run_config(8192, 1000, 6, trials, queries,
                                 seed=2006, mode="double")
    print(f"double/independent FP ratio = {fp_double/fps[6]:.4f}")
    run_config(8192, 1000, 6, trials, queries, seed=3006, mode="identical")
    # m/n robustness
    run_config(4096, 1000, 3, trials, queries, seed=4003)
    run_config(16384, 1000, 11, trials, queries * 4, seed=4011)


if __name__ == "__main__":
    main()

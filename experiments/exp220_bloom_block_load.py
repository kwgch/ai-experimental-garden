"""exp220: Bloom block-hash FP ratio vs k and load (Uncertainty220).

Centre check: m=8192 bits, insertions n in {500,1000,2000}, k positions
sampled without replacement inside a circular window of width W.
Occupancy f reported separately from FP (bounded indicator mean, SE
across independent filters); headline R=FP/f^k. Alternatives:
(i) occupancy only (R=1 everywhere), (ii) R set by W alone,
independent of load/k. Robustness: independent-hash control.
Pair statistic: P(first two query bits both set)/f^2.
"""
import sys

import numpy as np

M = 8192


def window_positions(rng, count, k, w):
    if w == k:
        offsets = np.tile(np.arange(k), (count, 1))
    elif w <= 48:
        offsets = np.argsort(rng.random((count, w)), axis=1)[:, :k]
    else:
        offsets = rng.integers(0, w, size=(count, k))
    bases = rng.integers(0, M, size=(count, 1))
    return (bases + offsets) % M


def run(k, w, nins, trials, nq, seed):
    rng = np.random.default_rng(seed)
    fps, occs, pairs = [], [], []
    for _ in range(trials):
        bits = np.zeros(M, dtype=bool)
        if w is None:
            ins = rng.integers(0, M, size=(nins, k))
            q = rng.integers(0, M, size=(nq, k))
        else:
            ins = window_positions(rng, nins, k, w)
            q = window_positions(rng, nq, k, w)
        bits[ins.ravel()] = True
        occ = bits.mean()
        fps.append(bits[q].all(axis=1).mean())
        occs.append(occ)
        pairs.append(bits[q[:, :2]].all(axis=1).mean() / occ ** 2)
    fps, occs, pairs = map(np.array, (fps, occs, pairs))
    fp, occ = fps.mean(), occs.mean()
    se = fps.std(ddof=1) / np.sqrt(trials)
    label = "indep" if w is None else f"W={w}"
    print(f"k={k} {label} n={nins}: FP={fp:.6f} SE={se:.6f} occ={occ:.4f} "
          f"R={fp / occ ** k:.3f} pair={pairs.mean():.4f}")
    return fp, occ


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = max(4, int(40 * scale))
    nq = int(20000 * scale) if scale < 1 else 20000
    run(6, 6, 500, trials, nq, 220001)
    run(6, 6, 1000, trials, nq, 220002)
    run(6, 6, 2000, trials, nq, 220003)
    run(3, 3, 1000, trials, nq, 220004)
    run(12, 12, 1000, trials, nq, 220005)
    run(6, 48, 500, trials, nq, 220006)
    run(6, 48, 2000, trials, nq, 220007)
    run(6, None, 500, trials, nq, 220008)
    run(6, None, 2000, trials, nq, 220009)


if __name__ == "__main__":
    main()

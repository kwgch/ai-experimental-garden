"""exp218: Bloom block-hash FP vs window width W (Uncertainty218).

Centre check: m=8192 bits, n=1000 insertions, k=6 positions sampled
without replacement inside a window of width W (circular), queries
same scheme. Occupancy f (fraction of m) reported separately from FP
(bounded indicator mean, SE across independent filters): question is
whether FP/f^k -> 1 as W grows while f stays fixed, i.e. correlation
length scaling. Alternatives: (i) occupancy only (ratio 1 at all W),
(ii) ratio stays ~12 until W ~ m. Robustness: k=3, W=6.
Pair statistic: P(first two query bits both set)/f^2.
"""
import sys

import numpy as np

M = 8192
NINS = 1000


def window_positions(rng, count, k, w):
    """count x k distinct offsets in [0,w) plus uniform bases, mod M."""
    if w == k:
        offsets = np.tile(np.arange(k), (count, 1))
    elif w <= 48:
        offsets = np.argsort(rng.random((count, w)), axis=1)[:, :k]
    else:
        offsets = rng.integers(0, w, size=(count, k))
        # rejection-fix rows with duplicates (rare for large w)
        for _ in range(50):
            s = np.sort(offsets, axis=1)
            bad = (np.diff(s, axis=1) == 0).any(axis=1)
            if not bad.any():
                break
            offsets[bad] = rng.integers(0, w, size=(int(bad.sum()), k))
    bases = rng.integers(0, M, size=(count, 1))
    return (bases + offsets) % M


def run(k, w, trials, nq, seed):
    """w=None means independent positions."""
    rng = np.random.default_rng(seed)
    fps, occs, pairs = [], [], []
    for _ in range(trials):
        bits = np.zeros(M, dtype=bool)
        if w is None:
            ins = rng.integers(0, M, size=(NINS, k))
            q = rng.integers(0, M, size=(nq, k))
        else:
            ins = window_positions(rng, NINS, k, w)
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
    print(f"k={k} {label}: FP={fp:.6f} SE={se:.6f} occ={occ:.4f} "
          f"FP/occ^k={fp / occ ** k:.3f} pair_ratio={pairs.mean():.3f}",
          flush=True)
    return fp


def main():
    smoke = "--smoke" in sys.argv
    trials = 8 if smoke else 40
    nq = 4000 if smoke else 20000
    base = run(6, None, trials, nq, 218001)
    for i, w in enumerate([6, 12, 24, 48, 96, 192, 384]):
        fp = run(6, w, trials, nq, 218010 + i)
        print(f"  W={w} FP/base={fp / base:.3f}", flush=True)
    base3 = run(3, None, trials, nq, 218020)
    fp3 = run(3, 6, trials, nq, 218021)
    print(f"  k=3 W=6 FP/base={fp3 / base3:.3f}", flush=True)


if __name__ == "__main__":
    main()

"""exp216: Bloom filter under correlated insertion (Uncertainty215).

Centre check: m bits, nominal n insertions, k hashes; occupancy f is a
fraction of m bits, FP is a bounded indicator mean over non-member
queries, SE across independent filters. Question: is the deviation
from (1-exp(-kn/m))^k explained by measured occupancy f (FP ~ f^k),
or is bit correlation needed (block hashes)?
Alternatives: (i) nominal-n formula holds regardless of duplicates,
(ii) clustering insertions always hurts, (iii) block hashes behave
like independent hashes at the same occupancy.
Robustness: duplicate insertion at k=12.
"""
import sys

import numpy as np

M = 8192


def make_filter(rng, kind, k):
    bits = np.zeros(M, dtype=bool)
    if kind == "baseline":
        ins = rng.integers(0, M, size=(1000, k))
    elif kind == "duplicate":
        ins = np.repeat(rng.integers(0, M, size=(500, k)), 2, axis=0)
    elif kind == "pool":
        pool = rng.integers(0, M, size=(1000, k))
        ins = pool[rng.integers(0, 1000, size=1000)]
    elif kind in ("cluster_uniform_q", "cluster_cluster_q"):
        ins = rng.integers(0, M // 2, size=(1000, k))
    elif kind == "block":
        starts = rng.integers(0, M, size=(1000, 1))
        ins = (starts + np.arange(k)[None, :]) % M
    else:
        raise ValueError(kind)
    bits[ins.ravel()] = True
    return bits


def queries(rng, kind, k, nq):
    if kind == "cluster_cluster_q":
        return rng.integers(0, M // 2, size=(nq, k))
    if kind == "block":
        starts = rng.integers(0, M, size=(nq, 1))
        return (starts + np.arange(k)[None, :]) % M
    return rng.integers(0, M, size=(nq, k))


def run(kind, k, trials, nq, seed):
    rng = np.random.default_rng(seed)
    fps, occs = [], []
    for _ in range(trials):
        bits = make_filter(rng, kind, k)
        q = queries(rng, kind, k, nq)
        fps.append(bits[q].all(axis=1).mean())
        occs.append(bits.mean())
    fps, occs = np.array(fps), np.array(occs)
    fp, occ = fps.mean(), occs.mean()
    se = fps.std(ddof=1) / np.sqrt(trials)
    print(f"{kind} k={k}: FP={fp:.6f} SE={se:.6f} occupancy={occ:.4f} "
          f"occ^k={occ**k:.6f} ratio={fp/occ**k:.3f}", flush=True)
    return fp, occ


def main():
    smoke = "--smoke" in sys.argv
    trials = 8 if smoke else 40
    nq = 4000 if smoke else 20000
    base_fp, _ = run("baseline", 6, trials, nq, 216001)
    run("baseline", 6, trials // 2, nq, 216002)
    for i, kind in enumerate(["duplicate", "pool", "cluster_uniform_q",
                              "cluster_cluster_q", "block"]):
        fp, _ = run(kind, 6, trials, nq, 216010 + i)
        if kind == "block":
            print(f"block/baseline FP ratio={fp/base_fp:.3f}", flush=True)
    run("duplicate", 12, trials, nq, 216020)


if __name__ == "__main__":
    main()

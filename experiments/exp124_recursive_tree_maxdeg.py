#!/usr/bin/env python3
"""Exp124 (follow-up, Uncertainty127): random recursive tree max degree.

Node i (birth order i=1..n) attaches to a uniform earlier node.
Measure max degree, root degree, argmax birth (oldest-first tie break)
at n=5000/50000/500000, plus an alt-seed replicate at n=500000.
"""
import math
import numpy as np


def degrees_from_parents(parents, n):
    """parents[k] = parent (0-based) of node k+1 (0-based index)."""
    deg = np.zeros(n, dtype=np.int64)
    np.add.at(deg, np.asarray(parents), 1)          # children count
    deg[1:] += 1                                     # edge to parent
    return deg


def harmonic(n):
    return sum(1.0 / i for i in range(1, n + 1))


def run(n, trials, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(1, n)                            # 0-based node index
    maxdeg = np.empty(trials)
    rootdeg = np.empty(trials)
    argmax_birth = np.empty(trials)
    for t in range(trials):
        parents = (rng.random(n - 1) * idx).astype(np.int64)
        deg = degrees_from_parents(parents, n)
        am = int(np.argmax(deg))                     # oldest-first
        maxdeg[t] = deg[am]
        rootdeg[t] = deg[0]
        argmax_birth[t] = am + 1
    def se(a):
        return float(a.std(ddof=1) / math.sqrt(len(a)))
    print(f"n={n} trials={trials} seed={seed}")
    print(f"  maxdeg mean={maxdeg.mean():.3f} (SE {se(maxdeg):.3f}) "
          f"sd={maxdeg.std(ddof=1):.3f}")
    print(f"  rootdeg mean={rootdeg.mean():.3f} (SE {se(rootdeg):.3f}) "
          f"H_{{n-1}}={harmonic(n-1):.3f}")
    print(f"  maxdeg/rootdeg (means ratio)="
          f"{maxdeg.mean()/rootdeg.mean():.3f}")
    print(f"  P(argmax=root)={np.mean(argmax_birth == 1):.3f} "
          f"(SE {math.sqrt(np.mean(argmax_birth==1)*(1-np.mean(argmax_birth==1))/trials):.3f})")
    print(f"  argmax birth median={np.median(argmax_birth):.1f} "
          f"q25={np.quantile(argmax_birth,0.25):.1f} "
          f"q75={np.quantile(argmax_birth,0.75):.1f} "
          f"q90={np.quantile(argmax_birth,0.90):.1f} "
          f"mean={argmax_birth.mean():.1f}")
    print(f"  P(argmax birth>100)={np.mean(argmax_birth>100):.3f} "
          f"P(>1000)={np.mean(argmax_birth>1000):.3f}")
    return maxdeg.mean()


def main():
    m5 = run(5000, 1000, seed=124005)
    m50 = run(50000, 500, seed=124050)
    m500 = run(500000, 300, seed=124500)
    run(500000, 150, seed=987500)
    print(f"maxdeg increments: 5k->50k {m50-m5:.3f}, "
          f"50k->500k {m500-m50:.3f} (per e-fold "
          f"{(m500-m50)/math.log(10):.3f})")


if __name__ == "__main__":
    main()

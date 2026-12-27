"""exp256: HLL arithmetic-estimator tail + linear-counting occupancy variance."""
import math

import numpy as np


def var_empty(m, n):
    """Exact variance of #empty registers, n balls into m bins."""
    q = (1 - 1 / m) ** n
    r = (1 - 2 / m) ** n
    return m * q * (1 - q) + m * (m - 1) * (r - q * q)


def linear_estimate(v, m):
    return -m * math.log(v / m) if v > 0 else math.inf


def sample_registers_poissonized(rng, trials, m, lam):
    """M per register under Poissonization: P(M<=k)=exp(-lam/2^k), k>=0."""
    u = rng.random((trials, m))
    x = np.log2(lam / -np.log(u))
    return np.maximum(0, np.ceil(x)).astype(int)


def arith_ratio(reg, n):
    m = reg.shape[1]
    return m * np.mean(2.0 ** reg, axis=1) / n


def main():
    rng = np.random.default_rng(256)
    n = 100000
    reg = sample_registers_poissonized(rng, 2000, 1024, n / 1024)
    a = arith_ratio(reg, n)
    print(f"arith m1024: median={np.median(a):.3f} q90={np.quantile(a,0.9):.3f} "
          f"q99={np.quantile(a,0.99):.3f} mean2000={a.mean():.3f} "
          f"mean300={a[:300].mean():.3f} max={a.max():.1f} "
          f"mean/median={a.mean()/np.median(a):.3f}")
    print(f"  Mmax mean={reg.max(axis=1).mean():.3f} "
          f"P(Mmax>=25)={(reg.max(axis=1) >= 25).mean():.4f} "
          f"P(Mmax>=22)={(reg.max(axis=1) >= 22).mean():.4f}")
    reg64 = sample_registers_poissonized(rng, 2000, 64, n / 64)
    a64 = arith_ratio(reg64, n)
    print(f"arith m64: median={np.median(a64):.3f} q90={np.quantile(a64,0.9):.3f} "
          f"mean={a64.mean():.3f} max={a64.max():.1f}")
    # second seed median check
    rng2 = np.random.default_rng(1256)
    a2 = arith_ratio(sample_registers_poissonized(rng2, 1000, 1024, n / 1024), n)
    print(f"seed2 arith m1024 median={np.median(a2):.3f} mean={a2.mean():.3f}")

    m = 1024
    for nn in (100, 1000, 10000):
        trials = 2000
        vs = np.empty(trials)
        for t in range(trials):
            idx = rng.integers(0, m, size=nn)
            vs[t] = m - len(np.unique(idx))
        est = np.array([linear_estimate(v, m) for v in vs])
        finite = est[np.isfinite(est)]
        print(f"linear n{nn}: Vmean={vs.mean():.3f} Vsd={vs.std():.3f} "
              f"Vmedian={np.median(vs):.1f} P(V=0)={(vs == 0).mean():.4f} "
              f"formula sdV={math.sqrt(max(var_empty(m, nn),0)):.3f} "
              f"est/n mean={finite.mean()/nn:.4f} sd={finite.std()/nn:.4f} "
              f"median={np.median(finite)/nn:.4f}")


if __name__ == "__main__":
    main()

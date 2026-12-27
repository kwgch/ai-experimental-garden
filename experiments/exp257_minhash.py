"""exp257: MinHash Jaccard estimation - variance depends only on J and k."""
import numpy as np


def minhash_estimates(rng, union_size, inter_size, k, trials):
    """Each trial: k hash functions = random keys for union elements.
    Intersection = first inter_size elements. Estimate = fraction of
    hashes whose argmin lies in the intersection."""
    ests = np.empty(trials)
    for t in range(trials):
        keys = rng.random((union_size, k))
        argmin = keys.argmin(axis=0)
        ests[t] = (argmin < inter_size).mean()
    return ests


def bottomk_estimates(rng, union_size, inter_size, k, trials):
    ests = np.empty(trials)
    for t in range(trials):
        keys = rng.random(union_size)
        smallest = np.argpartition(keys, k)[:k]
        ests[t] = (smallest < inter_size).mean()
    return ests


def report(name, ests):
    se = ests.std(ddof=1) / np.sqrt(len(ests))
    print(f"{name}: mean={ests.mean():.4f} (SE={se:.4f}) median={np.median(ests):.4f} "
          f"sd={ests.std(ddof=1):.4f}")
    return ests


def main():
    rng = np.random.default_rng(257)
    trials = 2000
    # J=1/3: a=b=10000, i=5000, union=15000
    e_main = report("J=1/3 k128", minhash_estimates(rng, 15000, 5000, 128, trials))
    # second seed headline check
    rng2 = np.random.default_rng(1257)
    report("J=1/3 k128 seed2", minhash_estimates(rng2, 15000, 5000, 128, 500))
    # J=0.1: i=1818, union=18182
    report("J=0.1 k128", minhash_estimates(rng, 18182, 1818, 128, trials))
    # J=0.9: i=9474, union=10526
    report("J=0.9 k128", minhash_estimates(rng, 10526, 9474, 128, trials))
    # k scaling
    e16 = report("J=1/3 k16", minhash_estimates(rng, 15000, 5000, 16, trials))
    e1024 = report("J=1/3 k1024", minhash_estimates(rng, 15000, 5000, 1024, 500))
    print(f"sd ratio k16/k1024={e16.std(ddof=1)/e1024.std(ddof=1):.3f}")
    # small sets a=b=10, i=5, union=15
    e_small = report("small J=1/3 k128", minhash_estimates(rng, 15, 5, 128, trials))
    print(f"sd ratio small/large={e_small.std(ddof=1)/e_main.std(ddof=1):.3f}")
    # bottom-k
    e_bk = report("bottom-k128 J=1/3", bottomk_estimates(rng, 15000, 5000, 128, trials))
    print(f"sd ratio bottomk/minhash={e_bk.std(ddof=1)/e_main.std(ddof=1):.3f}")
    # subset: A=1000 subset of B=10000, union=10000, inter=1000, J=0.1
    report("subset J=0.1 k128", minhash_estimates(rng, 10000, 1000, 128, trials))
    # correlated: same hash reused for all k -> estimate is 0/1
    keys = rng.random((trials, 15000))
    argmin = keys.argmin(axis=1)
    e_corr = (argmin < 5000).astype(float)
    report("correlated k128", e_corr)
    print(f"correlated P(est=1)={(e_corr == 1).mean():.4f}")


if __name__ == "__main__":
    main()

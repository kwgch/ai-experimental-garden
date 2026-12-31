"""St. Petersburg payoff X=2^K, K~Geometric(p): median/CE vs capped mean vs batch mean."""
import numpy as np


def exact_capped_mean(m, p=0.5):
    """E[min(X, 2^m)] by exact sum; tail mass sits at the cap."""
    total = 0.0
    for k in range(1, m):
        total += (2.0 ** k) * p * (1 - p) ** (k - 1)
    total += (2.0 ** m) * (1 - p) ** (m - 1)  # P(K>=m)
    return total


def exact_mean(p):
    """E[X]=2p/(2p-1) for p>1/2, else inf."""
    return 2 * p / (2 * p - 1) if p > 0.5 else float("inf")


def draw(rng, p, size):
    k = rng.geometric(p, size=size)
    return k, np.ldexp(1.0, k)  # 2^k, may overflow only for absurd k


def batch_stats(n=10000, batches=2000, p=0.5, cap=None, seed=681):
    rng = np.random.default_rng(seed)
    means, shares = [], []
    for _ in range(batches):
        _, x = draw(rng, p, n)
        if cap is not None:
            x = np.minimum(x, cap)
        means.append(x.mean())
        shares.append(x.max() / x.sum())
    means, shares = np.array(means), np.array(shares)
    return dict(mean_of_means=float(means.mean()), median_mean=float(np.median(means)),
                sd_mean=float(means.std(ddof=1)), p_mean_gt30=float((means > 30).mean()),
                median_share=float(np.median(shares)), mean_share=float(shares.mean()),
                q90_mean=float(np.quantile(means, 0.9)))


def main():
    rng = np.random.default_rng(681)
    k, x = draw(rng, 0.5, 2_000_000)
    print(f"single p=0.5 reps=2000000 median={np.median(x):.0f} P(X=2)={(x == 2).mean():.4f} "
          f"E[log2X]={k.mean():.4f} CE={2 ** k.mean():.4f} sample_mean={x.mean():.2f} max={x.max():.3g}")
    for m in (10, 20):
        print(f"cap 2^{m} exact E[min]={exact_capped_mean(m):.4f} "
              f"sim={np.minimum(x, 2.0 ** m).mean():.4f}")
    b = batch_stats()
    print("batch n=10000 batches=2000:", {kk: round(vv, 4) for kk, vv in b.items()})
    bc = batch_stats(cap=1024.0, seed=682)
    print("batch capped1024:", {kk: round(vv, 4) for kk, vv in bc.items()})
    k6, x6 = draw(rng, 0.6, 2_000_000)
    print(f"robust p=0.6 median={np.median(x6):.0f} CE={2 ** k6.mean():.4f} "
          f"exact_mean={exact_mean(0.6):.4f} sample_mean={x6.mean():.3f} capped20={np.minimum(x6, 2.0**20).mean():.3f}")


if __name__ == "__main__":
    main()

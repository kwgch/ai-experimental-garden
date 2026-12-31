"""CRP scaling: alpha sweep, n sweep, table-size spectrum."""
import numpy as np


def simulate(alpha=1.0, n=1000, reps=4000, seed=680, kcap=160):
    rng = np.random.default_rng(seed)
    sizes = np.zeros((reps, kcap), dtype=np.int64)
    sizes[:, 0] = 1
    rows = np.arange(reps)
    for i in range(1, n):
        u = rng.random(reps) * (i + alpha) - alpha
        cum = np.cumsum(sizes, axis=1)
        choice = (cum <= u[:, None]).sum(axis=1)
        new_slot = (sizes > 0).sum(axis=1)
        choice = np.where(u < 0, new_slot, choice)
        assert choice.max() < kcap - 1
        sizes[rows, choice] += 1
    return sizes


def summarize(sizes, n):
    K = (sizes > 0).sum(axis=1).astype(float)
    largest = sizes.max(axis=1) / n
    singletons = (sizes == 1).sum(axis=1).astype(float)
    return dict(K_mean=float(K.mean()), K_median=float(np.median(K)),
                K_se=float(K.std(ddof=1) / np.sqrt(len(K))),
                largest_mean=float(largest.mean()), largest_median=float(np.median(largest)),
                singleton_mean=float(singletons.mean()),
                singleton_se=float(singletons.std(ddof=1) / np.sqrt(len(K))))


def exact_K_mean(alpha, n):
    return sum(alpha / (i + alpha) for i in range(n))


if __name__ == "__main__":
    for alpha in [0.25, 0.5, 1.0, 2.0, 4.0]:
        s = simulate(alpha=alpha, n=1000, reps=8000, seed=680)
        print(f"alpha={alpha} exact_K={exact_K_mean(alpha,1000):.4f} "
              f"exact_singleton={1000*alpha/(999+alpha):.4f}", summarize(s, 1000))
    for n, reps in [(100, 20000), (1000, 8000), (10000, 2000)]:
        s = simulate(alpha=1.0, n=n, reps=reps, seed=681)
        print(f"n={n} exact_K={exact_K_mean(1.0,n):.4f}", summarize(s, n))
    s = simulate(alpha=1.0, n=1000, reps=8000, seed=680)
    for k in range(1, 8):
        cnt = (s == k).sum(axis=1).astype(float)
        print(f"size{k} mean={cnt.mean():.4f} median={np.median(cnt):.1f} 1/k={1/k:.4f}")

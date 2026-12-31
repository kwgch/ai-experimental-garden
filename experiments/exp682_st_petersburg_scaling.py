"""St. Petersburg scaling: batch-median growth in n, max share, cap and p sweeps."""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp681_st_petersburg import batch_stats, exact_capped_mean, exact_mean, draw


def slope(xs, ys):
    xs, ys = np.array(xs, float), np.array(ys, float)
    return float(((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum())


def main():
    ns = [100, 1000, 10000, 100000]
    med, share = [], []
    for i, n in enumerate(ns):
        b = batch_stats(n=n, batches=2000 if n <= 10000 else 500, seed=700 + i)
        med.append(b["median_mean"]); share.append(b["median_share"])
        print(f"n={n} median_batch_mean={b['median_mean']:.3f} log2n={np.log2(n):.2f} "
              f"median_max_share={b['median_share']:.4f} p_mean_gt30={b['p_mean_gt30']:.3f}")
    print(f"slope per doubling={slope(np.log2(ns), med):.3f}")
    for m in (5, 10, 15, 20):
        print(f"cap 2^{m} exact E[min]={exact_capped_mean(m):.4f} (m+1={m + 1})")
    rng = np.random.default_rng(682)
    for p in (0.4, 0.5, 0.6, 0.8):
        k, x = draw(rng, p, 2_000_000)
        print(f"p={p} median={np.median(x):.0f} CE={2 ** k.mean():.4f} "
              f"exact_mean={exact_mean(p)} sample_mean={x.mean():.3f}")


if __name__ == "__main__":
    main()

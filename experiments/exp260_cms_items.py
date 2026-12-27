"""exp260: CMS Zipf error vs item-count truncation (Uncertainty260).

Stream of N draws from Zipf(alpha) truncated to `items` ranks
(rejection of ranks > items). Only items that appear are placed.
Absent-item query error = min over d rows of counter at random bucket.
"""
import numpy as np


def zipf_stream(rng, alpha, items, N):
    out = []
    got = 0
    while got < N:
        draw = rng.zipf(alpha, size=int((N - got) * 1.2) + 100)
        draw = draw[draw <= items]
        out.append(draw)
        got += len(draw)
    return np.concatenate(out)[:N] - 1  # 0-based ranks


def errors(rng, alpha, items, N=200000, w=2048, d=4, trials=40, Q=4000):
    pooled, trial_means, distinct = [], [], []
    for _ in range(trials):
        stream = zipf_stream(rng, alpha, items, N)
        uniq, counts = np.unique(stream, return_counts=True)
        distinct.append(len(uniq))
        pos = rng.integers(0, w, size=(d, len(uniq)))
        counters = np.zeros((d, w))
        for r in range(d):
            counters[r] = np.bincount(pos[r], weights=counts, minlength=w)
        qpos = rng.integers(0, w, size=(d, Q))
        e = np.stack([counters[r][qpos[r]] for r in range(d)]).min(axis=0)
        pooled.append(e)
        trial_means.append(e.mean())
    return np.concatenate(pooled), np.array(trial_means), np.mean(distinct)


def report(name, pooled, trial_means, distinct):
    se = trial_means.std(ddof=1) / np.sqrt(len(trial_means))
    print(f"{name}: mean={pooled.mean():.4f} (trialSE={se:.4f}) "
          f"median={np.median(pooled):.4f} sd={pooled.std():.4f} "
          f"P0={np.mean(pooled==0):.4f} q90={np.quantile(pooled,0.9):.4f} "
          f"max={pooled.max():.1f} distinct={distinct:.1f}")
    return pooled.mean()


def main():
    rng = np.random.default_rng(260)
    means = {}
    for items in (2000, 20000, 200000, 2000000):
        pooled, tm, dist = errors(rng, 1.5, items)
        means[items] = report(f"alpha1.5 items={items}", pooled, tm, dist)
    rng2 = np.random.default_rng(1260)
    pooled, tm, dist = errors(rng2, 1.5, 200000, trials=20)
    report("alpha1.5 items=200000 seed2", pooled, tm, dist)
    print(f"diff 2M-200k={means[2000000]-means[200000]:.4f}")
    for alpha in (1.25, 2.0):
        m = {}
        for items in (20000, 200000):
            pooled, tm, dist = errors(rng, alpha, items)
            m[items] = report(f"alpha{alpha} items={items}", pooled, tm, dist)
        print(f"alpha{alpha} ratio 200k/20k={m[200000]/m[20000]:.4f} "
              f"diff={m[200000]-m[20000]:.4f}")


if __name__ == "__main__":
    main()

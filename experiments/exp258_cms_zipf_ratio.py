"""exp258: CMS Zipf mean/median ratio vs alpha, load, heavy count, CU.
Follow-up of Uncertainty257 (exp255)."""
import numpy as np


def counters_from_positions(pos, w, weights=None):
    d = pos.shape[0]
    out = np.zeros((d, w), dtype=np.float64)
    for r in range(d):
        out[r] = np.bincount(pos[r], weights=weights, minlength=w)
    return out


def zipf_errors(rng, alpha, items, N, w, trials, Q=2000, d=4):
    probs = np.arange(1, items + 1, dtype=float) ** (-alpha)
    probs /= probs.sum()
    errs, trial_means = [], []
    for _ in range(trials):
        counts = rng.multinomial(N, probs).astype(float)
        pos = rng.integers(0, w, size=(d, items))
        counters = counters_from_positions(pos, w, weights=counts)
        qpos = rng.integers(0, w, size=(d, Q))
        vals = np.stack([counters[r][qpos[r]] for r in range(d)])
        e = vals.min(axis=0)
        errs.append(e)
        trial_means.append(e.mean())
    return np.concatenate(errs), np.array(trial_means)


def report(name, pooled, trial_means):
    se = trial_means.std(ddof=1) / np.sqrt(len(trial_means))
    med = np.median(pooled)
    ratio = pooled.mean() / med if med > 0 else float("inf")
    print(f"{name}: mean={pooled.mean():.4f} (trialSE={se:.4f}) median={med:.4f} "
          f"sd={pooled.std():.4f} q90={np.quantile(pooled, 0.9):.4f} "
          f"max={pooled.max():.1f} mean/median={ratio:.4f}")
    return pooled.mean(), med, ratio


def heavy_errors(rng, h, H=10240, w=1024, N=10240, trials=100, Q=2000, d=4):
    errs, trial_means = [], []
    for _ in range(trials):
        pos = rng.integers(0, w, size=(d, N))
        counters = counters_from_positions(pos, w)
        if h > 0:
            hpos = rng.integers(0, w, size=(d, h))
            for r in range(d):
                counters[r] += np.bincount(hpos[r], minlength=w) * H
        qpos = rng.integers(0, w, size=(d, Q))
        vals = np.stack([counters[r][qpos[r]] for r in range(d)])
        e = vals.min(axis=0)
        errs.append(e)
        trial_means.append(e.mean())
    return np.concatenate(errs), np.array(trial_means)


def cu_vs_standard(rng, alpha, items=20000, N=50000, w=512, trials=30, Q=2000, d=4):
    probs = np.arange(1, items + 1, dtype=float) ** (-alpha)
    probs /= probs.sum()
    cu_means, std_means = [], []
    for _ in range(trials):
        stream = rng.choice(items, size=N, p=probs)
        pos = rng.integers(0, w, size=(d, items))
        counts = np.bincount(stream, minlength=items).astype(float)
        std = counters_from_positions(pos, w, weights=counts)
        cu = np.zeros((d, w))
        cols = [pos[r][stream] for r in range(d)]
        for i in range(N):
            vals = [cu[r][cols[r][i]] for r in range(d)]
            mn = min(vals)
            for r in range(d):
                if vals[r] == mn:
                    cu[r][cols[r][i]] += 1
        assert (cu <= std + 1e-9).all()
        qpos = rng.integers(0, w, size=(d, Q))
        e_cu = np.stack([cu[r][qpos[r]] for r in range(d)]).min(axis=0)
        e_std = np.stack([std[r][qpos[r]] for r in range(d)]).min(axis=0)
        cu_means.append(e_cu.mean())
        std_means.append(e_std.mean())
    return np.mean(cu_means), np.mean(std_means)


def main():
    rng = np.random.default_rng(258)
    for alpha in (0.5, 1.0, 1.5, 2.0):
        pooled, tm = zipf_errors(rng, alpha, 20000, 200000, 2048, 60)
        report(f"zipf alpha{alpha} w2048", pooled, tm)
    # second seed for alpha1.5 headline
    rng2 = np.random.default_rng(1258)
    pooled, tm = zipf_errors(rng2, 1.5, 20000, 200000, 2048, 30)
    report("zipf alpha1.5 seed2", pooled, tm)
    # load sweep alpha=1
    for w in (512, 8192):
        pooled, tm = zipf_errors(rng, 1.0, 20000, 200000, w, 60)
        report(f"zipf alpha1 w{w}", pooled, tm)
    # heavy count sweep
    for h in (100, 300, 1000):
        pooled, tm = heavy_errors(rng, h)
        report(f"heavy h{h}", pooled, tm)
    # conservative update alpha dependence
    for alpha in (0.5, 1.5):
        cu, std = cu_vs_standard(rng, alpha)
        print(f"CU alpha{alpha}: cu={cu:.4f} std={std:.4f} ratio={cu/std:.4f}")


if __name__ == "__main__":
    main()

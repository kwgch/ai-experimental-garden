"""exp255: Count-Min Sketch absent-item error = distribution of row minimum."""
import numpy as np


def counters_from_positions(pos, w, weights=None):
    """pos: (d, n_items) hash positions. Returns (d, w) counters."""
    d = pos.shape[0]
    out = np.zeros((d, w), dtype=np.float64)
    for r in range(d):
        out[r] = np.bincount(pos[r], weights=weights, minlength=w)
    return out


def query_values(counters, qpos):
    """qpos: (d, n_queries). Returns (d, n_queries) counter values."""
    d = qpos.shape[0]
    return np.stack([counters[r][qpos[r]] for r in range(d)])


def conservative_update(pos, w):
    """Insert each column of pos (d, n) incrementing only min counters."""
    d, n = pos.shape
    counters = np.zeros((d, w), dtype=np.float64)
    for i in range(n):
        vals = [counters[r][pos[r, i]] for r in range(d)]
        mn = min(vals)
        for r in range(d):
            if vals[r] == mn:
                counters[r][pos[r, i]] += 1
    return counters


def summarize(name, per_trial_mean, pooled):
    tm = np.asarray(per_trial_mean, dtype=float)
    se = tm.std(ddof=1) / np.sqrt(len(tm)) if len(tm) > 1 else 0.0
    print(f"{name}: mean={pooled.mean():.4f} (trialSE={se:.4f}) "
          f"median={np.median(pooled):.4f} sd={pooled.std():.4f} "
          f"q90={np.quantile(pooled, 0.9):.4f} max={pooled.max():.1f}")
    return pooled.mean()


def main():
    rng = np.random.default_rng(255)
    w, N, Q, trials, dmax = 1024, 10240, 2000, 200, 8
    errs = {d: [] for d in (1, 4, 8)}
    errs_h = {d: [] for d in (1, 4)}
    trial_means = {d: [] for d in (1, 4, 8)}
    trial_means_h4 = []
    counter_mean_h = []
    H = 10240
    for _ in range(trials):
        pos = rng.integers(0, w, size=(dmax, N))
        counters = counters_from_positions(pos, w)
        qpos = rng.integers(0, w, size=(dmax, Q))
        vals = query_values(counters, qpos)
        for d in (1, 4, 8):
            e = vals[:d].min(axis=0)
            errs[d].append(e)
            trial_means[d].append(e.mean())
        # heavy item: one extra item with count H at random positions
        hpos = rng.integers(0, w, size=dmax)
        ch = counters.copy()
        for r in range(dmax):
            ch[r][hpos[r]] += H
        counter_mean_h.append(ch[:4].mean())
        vh = query_values(ch, qpos)
        for d in (1, 4):
            errs_h[d].append(vh[:d].min(axis=0))
        trial_means_h4.append(vh[:4].min(axis=0).mean())

    for d in (1, 4, 8):
        summarize(f"singles d{d}", trial_means[d], np.concatenate(errs[d]))
    e4 = np.concatenate(errs[4])
    print(f"singles d4 P(err>=10)={(e4 >= 10).mean():.4f} "
          f"P(err=0)={(e4 == 0).mean():.5f}")
    summarize("heavy d4", trial_means_h4, np.concatenate(errs_h[4]))
    print(f"heavy counter mean={np.mean(counter_mean_h):.3f}")
    eh1 = np.concatenate(errs_h[1])
    summarize("heavy d1", [eh1.mean()], eh1)
    print(f"heavy d1 P(err>=1000)={(eh1 >= 1000).mean():.5f}")

    # Zipf alpha=1 stream
    items, Nz, wz, tz = 20000, 200000, 2048, 60
    probs = 1.0 / np.arange(1, items + 1)
    probs /= probs.sum()
    z_errs, z_trial, z_counter = [], [], []
    for _ in range(tz):
        counts = rng.multinomial(Nz, probs).astype(float)
        pos = rng.integers(0, wz, size=(4, items))
        counters = counters_from_positions(pos, wz, weights=counts)
        z_counter.append(counters.mean())
        qpos = rng.integers(0, wz, size=(4, Q))
        e = query_values(counters, qpos).min(axis=0)
        z_errs.append(e)
        z_trial.append(e.mean())
    zp = np.concatenate(z_errs)
    summarize("zipf d4", z_trial, zp)
    print(f"zipf counter mean={np.mean(z_counter):.3f} "
          f"mean/median={zp.mean() / np.median(zp):.3f}")

    # conservative update vs standard, same positions
    cu_errs, cu_trial, std_trial = [], [], []
    for _ in range(100):
        pos = rng.integers(0, w, size=(4, N))
        std = counters_from_positions(pos, w)
        cu = conservative_update(pos, w)
        assert (cu <= std + 1e-9).all()
        qpos = rng.integers(0, w, size=(4, Q))
        e_cu = query_values(cu, qpos).min(axis=0)
        e_std = query_values(std, qpos).min(axis=0)
        cu_errs.append(e_cu)
        cu_trial.append(e_cu.mean())
        std_trial.append(e_std.mean())
    cp = np.concatenate(cu_errs)
    summarize("conservative d4", cu_trial, cp)
    print(f"CU/standard mean ratio={np.mean(cu_trial) / np.mean(std_trial):.4f} "
          f"(standard mean={np.mean(std_trial):.4f})")

    # second seed check for headline d4
    rng2 = np.random.default_rng(1255)
    means = []
    for _ in range(50):
        pos = rng2.integers(0, w, size=(4, N))
        counters = counters_from_positions(pos, w)
        qpos = rng2.integers(0, w, size=(4, Q))
        means.append(query_values(counters, qpos).min(axis=0).mean())
    print(f"seed2 singles d4 mean={np.mean(means):.4f}")


if __name__ == "__main__":
    main()

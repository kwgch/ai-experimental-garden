"""exp577 transfer C x B: standard map KAM threshold and sticky median separation.

Map: p' = p + K sin(x); x' = x + p' (x kept mod 2pi, p unwrapped).
Ensemble of initial conditions, displacement dp = p_t - p_0.
"""
import sys
import numpy as np

TWO_PI = 2.0 * np.pi


def run_ensemble(K, n=20000, t_max=10000, seed=1, p0_mode="uniform",
                 checkpoints=(100, 1000, 10000)):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, TWO_PI, n)
    if p0_mode == "uniform":
        p = rng.uniform(-np.pi, np.pi, n)
    elif p0_mode == "zero":
        p = np.zeros(n)
    else:
        raise ValueError(p0_mode)
    p0 = p.copy()
    out = {}
    cps = set(checkpoints)
    for t in range(1, t_max + 1):
        p = p + K * np.sin(x)
        x = np.mod(x + p, TWO_PI)
        if t in cps:
            dp = p - p0
            adp = np.abs(dp)
            msd = float(np.mean(dp * dp))
            out[t] = {
                "msd": msd,
                "msd_per_t": msd / t,
                "mean_dp": float(np.mean(dp)),
                "median_abs": float(np.median(adp)),
                "median_ratio": float(np.median(adp) / np.sqrt(msd)) if msd > 0 else 0.0,
                "q90_abs": float(np.quantile(adp, 0.9)),
                "frac_gt_2pi": float(np.mean(adp > TWO_PI)),
                "max_abs": float(np.max(adp)),
            }
    return out


def fmt(K, label, res):
    for t in sorted(res):
        r = res[t]
        print(f"K={K} {label} t={t} MSD={r['msd']:.4f} MSD/t={r['msd_per_t']:.5f} "
              f"mean_dp={r['mean_dp']:+.4f} median|dp|={r['median_abs']:.4f} "
              f"med_ratio={r['median_ratio']:.4f} q90={r['q90_abs']:.4f} "
              f"frac>2pi={r['frac_gt_2pi']:.4f} max={r['max_abs']:.2f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    n = 2000 if smoke else 20000
    t_max = 1000 if smoke else 10000
    cps = (100, 1000) if smoke else (100, 1000, 10000)
    for K in (0.5, 1.2, 2.0, 5.0):
        fmt(K, "uniform seed1", run_ensemble(K, n, t_max, seed=1, checkpoints=cps))
    if not smoke:
        for K in (1.2, 2.0):
            fmt(K, "uniform seed2", run_ensemble(K, n, t_max, seed=2, checkpoints=cps))
        fmt(2.0, "p0=0 seed1",
            run_ensemble(2.0, n, t_max, seed=1, p0_mode="zero", checkpoints=cps))


if __name__ == "__main__":
    main()

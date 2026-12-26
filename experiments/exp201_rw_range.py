"""exp201: range of simple random walk by dimension.
1D ~ sqrt(8n/pi), 2D ~ pi n/ln n, 3D ~ (1-p_return) n, p_return=0.340537.
Alternative: uniform sampling of diffusive volume -> 3D new-site rate ~1.
"""
import sys
import numpy as np

def range_size(steps):
    """steps: (n, d) increments; range includes origin."""
    pos = np.vstack([np.zeros((1, steps.shape[1]), dtype=np.int64),
                     np.cumsum(steps, axis=0)])
    return len(np.unique(pos, axis=0))

def walk_range(rng, n, d, lazy=0.0, drift_x=0.0):
    # axis choice: drift adds mass to +x
    probs = np.full(2 * d, 1.0 / (2 * d))
    if drift_x:
        probs[0] += drift_x          # +x
        probs[1] -= drift_x          # -x
    if lazy:
        probs = probs * (1 - lazy)
        probs = np.append(probs, lazy)
    choice = rng.choice(len(probs), size=n, p=probs)
    steps = np.zeros((n, d), dtype=np.int64)
    for k in range(2 * d):
        axis, sign = k // 2, (1 if k % 2 == 0 else -1)
        steps[choice == k, axis] = sign
    return range_size(steps)

def run(seed=201, scale=1):
    rng = np.random.default_rng(seed)
    out = {}
    def batch(label, n, d, trials, **kw):
        vals = np.array([walk_range(rng, n, d, **kw) for _ in range(trials)], float)
        out[label] = vals
        print(f"{label}: n={n} trials={trials} mean={vals.mean():.4f} "
              f"se={vals.std(ddof=1)/np.sqrt(trials):.4f} median={np.median(vals):.1f} "
              f"sd={vals.std(ddof=1):.4f} mean/n={vals.mean()/n:.5f}", flush=True)
        return vals
    t = lambda x: max(2, int(x * scale))
    batch("3d_n100k", 100000, 3, t(200))
    batch("3d_n100k_seed2", 100000, 3, t(100))  # same rng stream continues; label only
    batch("2d_n100k", 100000, 2, t(200))
    batch("2d_n10k", 10000, 2, t(400))
    batch("1d_n10k", 10000, 1, t(2000))
    batch("3d_lazy", 100000, 3, t(200), lazy=0.5)
    batch("3d_drift", 100000, 3, t(200), drift_x=0.1333333)  # +x prob 0.30, -x 0.0333
    v = out["3d_n100k"] / 100000
    print(f"3d frac mean={v.mean():.5f} sd={v.std(ddof=1):.5f}")
    r2 = out["2d_n100k"].mean() / (np.pi * 100000 / np.log(100000))
    print(f"2d ratio to pi n/ln n = {r2:.4f}")
    print(f"2d frac ratio 100k/10k = {(out['2d_n100k'].mean()/100000)/(out['2d_n10k'].mean()/10000):.4f}")
    v1 = out["1d_n10k"]
    print(f"1d median/mean={np.median(v1)/v1.mean():.4f} sd={v1.std(ddof=1):.2f} "
          f"sqrt(8n/pi)={np.sqrt(8*10000/np.pi):.2f}")
    return out

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    run(scale=scale)

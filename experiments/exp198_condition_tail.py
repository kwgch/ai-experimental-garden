"""exp198 follow-up (Uncertainty197): square Gaussian condition-number tail.

Direct SVD (not Gram eigenvalues). X=cond/n; test P(X>t) ~ c/t, truncated
means growing like c ln T, quantiles vs raw mean (heavy tail: mean unstable).
"""
import numpy as np

def cond_ratios(n, trials, rng, rademacher=False, batch=500):
    out = []
    done = 0
    while done < trials:
        b = min(batch, trials - done)
        if rademacher:
            a = rng.choice([-1.0, 1.0], size=(b, n, n))
        else:
            a = rng.standard_normal((b, n, n))
        s = np.linalg.svd(a, compute_uv=False)
        out.append((s[:, 0] / s[:, -1]) / n)
        done += b
    return np.concatenate(out)

def report(name, x):
    print(f"{name}: trials={len(x)} median={np.median(x):.4f} mean={x.mean():.4f} "
          f"sd={x.std(ddof=1):.2f} q90={np.quantile(x,0.9):.3f} q99={np.quantile(x,0.99):.2f} max={x.max():.1f}")
    for t in [1, 2, 5, 10, 20, 50, 100, 200]:
        p = (x > t).mean()
        print(f"  P(X>{t})={p:.5f} se={np.sqrt(p*(1-p)/len(x)):.5f} c=t*p={t*p:.3f}")
    for T in [10, 100, 1000]:
        print(f"  E[min(X,{T})]={np.minimum(x,T).mean():.4f}")
    print(f"  ratio P>20/P>10={(x>20).mean()/(x>10).mean():.4f}")

def main():
    rng = np.random.default_rng(198001)
    x = cond_ratios(100, 20000, rng)
    report("gaussian n=100", x)
    print(f"mean first1000={x[:1000].mean():.3f} mean first5000={x[:5000].mean():.3f} full={x.mean():.3f}")
    rng2 = np.random.default_rng(198002)
    x2 = cond_ratios(100, 5000, rng2)
    report("gaussian n=100 seed2", x2)
    x50 = cond_ratios(50, 20000, rng)
    report("gaussian n=50", x50)
    # robustness: Rademacher singular atom at n=20 (smin ~ 0)
    trials, n = 20000, 20
    sing = 0
    done = 0
    while done < trials:
        b = min(1000, trials - done)
        a = rng.choice([-1.0, 1.0], size=(b, n, n))
        s = np.linalg.svd(a, compute_uv=False)
        sing += int((s[:, -1] < 1e-10).sum())
        done += b
    print(f"rademacher n=20 singular_rate={sing/trials:.5f} count={sing}/{trials}")

if __name__ == "__main__":
    main()

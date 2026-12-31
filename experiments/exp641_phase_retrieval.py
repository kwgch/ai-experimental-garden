"""exp641: real phase retrieval. y=|A x|, spectral init + Wirtinger flow.

x unit norm in R^n, A rows iid N(0,I) (or Rademacher). alpha=m/n.
Injectivity threshold m>=2n-1. Sign-oracle alternative mechanism.
"""
import statistics

import numpy as np


def relerr(z, x):
    """Sign-invariant relative error min(||z-x||,||z+x||)/||x||."""
    return float(min(np.linalg.norm(z - x), np.linalg.norm(z + x)) / np.linalg.norm(x))


def spectral_init(A, y):
    m = A.shape[0]
    Y = (A * (y ** 2)[:, None]).T @ A / m
    vals, vecs = np.linalg.eigh(Y)
    return float(np.sqrt(np.mean(y ** 2))) * vecs[:, -1], float(vals[-1])


def objective(A, y, z):
    r = (A @ z) ** 2 - y ** 2
    return float(np.mean(r ** 2) / 4.0)


def wirtinger(A, y, mu=0.25, iters=500, z0=None, track_x=None):
    """Gradient descent on f(z)=(1/4m)sum((a.z)^2-y^2)^2 with Armijo
    backtracking from initial step mu (smoke test showed fixed mu=0.25
    diverges far from x: finite-m cubic term, Jacobian eigenvalues up to ~8).
    Near x (unit), gradient Jacobian eigenvalues 2 (perp) and 6 (parallel),
    so mu<1/3 for local stability; mu=0.25 gives contraction 0.5 both ways
    when the full step is accepted."""
    m = A.shape[0]
    z = spectral_init(A, y)[0].copy() if z0 is None else z0.astype(float).copy()
    hist = []
    for _ in range(iters):
        Az = A @ z
        grad = A.T @ ((Az ** 2 - y ** 2) * Az) / m
        g2 = float(grad @ grad)
        if g2 == 0.0:
            if track_x is not None:
                hist.append(relerr(z, track_x))
            continue
        f0 = float(np.mean((Az ** 2 - y ** 2) ** 2) / 4.0)
        step = mu
        for _bt in range(40):
            z_new = z - step * grad
            if np.all(np.isfinite(z_new)) and objective(A, y, z_new) <= f0 - 1e-4 * step * g2:
                break
            step *= 0.5
        z = z_new
        if track_x is not None:
            hist.append(relerr(z, track_x))
    return z, hist


def make(n, alpha, rng, mode="gaussian", noise=0.0):
    m = int(round(alpha * n))
    x = rng.standard_normal(n)
    x = x / np.linalg.norm(x)
    if mode == "rademacher":
        A = rng.choice([-1.0, 1.0], size=(m, n))
    else:
        A = rng.standard_normal((m, n))
    clean = A @ x
    if noise > 0:
        y = np.abs(clean + noise * rng.standard_normal(m))
    else:
        y = np.abs(clean)
    return A, x, y, clean


def truncated_spectral_init(A, y, kappa=9.0):
    """Spectral init keeping only y_i^2 <= kappa*mean(y^2) (heavy-tail guard)."""
    m = A.shape[0]
    keep = y ** 2 <= kappa * np.mean(y ** 2)
    Y = (A[keep] * (y[keep] ** 2)[:, None]).T @ A[keep] / m
    vals, vecs = np.linalg.eigh(Y)
    return float(np.sqrt(np.mean(y ** 2))) * vecs[:, -1], float(vals[-1])


def trial(n=64, alpha=4.0, rng=None, mode="gaussian", mu=0.25, iters=500, noise=0.0,
          init="plain"):
    rng = rng or np.random.default_rng(0)
    A, x, y, _ = make(n, alpha, rng, mode=mode, noise=noise)
    if init == "truncated":
        z0, lam = truncated_spectral_init(A, y)
    else:
        z0, lam = spectral_init(A, y)
    init_corr = abs(float(z0 @ x) / np.linalg.norm(z0))
    z, _ = wirtinger(A, y, mu=mu, iters=iters, z0=z0)
    err = relerr(z, x)
    return {"err": err, "success": err < 1e-3, "init_corr": init_corr, "lam_max": lam}


def oracle(A, x, signs):
    """Least squares with given signs: solve A z = signs*|A x| (min norm)."""
    y = np.abs(A @ x)
    z, *_ = np.linalg.lstsq(A, signs * y, rcond=None)
    return relerr(z, x)


def oracle_trial(n=64, alpha=1.0, rng=None, sign_mode="true"):
    rng = rng or np.random.default_rng(0)
    A, x, y, clean = make(n, alpha, rng)
    if sign_mode == "true":
        signs = np.sign(clean)
    else:
        signs = rng.choice([-1.0, 1.0], size=A.shape[0])
    return oracle(A, x, signs)


def summarize(label, errs, extra=""):
    succ = statistics.mean(1.0 if e < 1e-3 else 0.0 for e in errs)
    print(f"{label}: reps={len(errs)} success={succ:.3f} "
          f"err_mean={statistics.mean(errs):.6g} err_median={statistics.median(errs):.6g} {extra}",
          flush=True)
    return succ


def run(reps=50):
    for alpha in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
        rng = np.random.default_rng(641000 + int(alpha * 10))
        res = [trial(alpha=alpha, rng=rng) for _ in range(reps)]
        mid = statistics.mean(1.0 if 0.01 <= r["err"] <= 0.5 else 0.0 for r in res)
        summarize(f"gaussian alpha={alpha}", [r["err"] for r in res],
                  f"init_corr_mean={statistics.mean(r['init_corr'] for r in res):.3f} "
                  f"init_corr_median={statistics.median(r['init_corr'] for r in res):.3f} "
                  f"mid_frac={mid:.3f} lam_max_mean={statistics.mean(r['lam_max'] for r in res):.3f}")
    for alpha, mode in [(1.0, "true"), (0.75, "true"), (4.0, "random")]:
        rng = np.random.default_rng(642000 + int(alpha * 10) + (0 if mode == "true" else 7))
        errs = [oracle_trial(alpha=alpha, rng=rng, sign_mode=mode) for _ in range(reps)]
        summarize(f"oracle sign={mode} alpha={alpha}", errs)
    rng = np.random.default_rng(643000)
    res = [trial(alpha=4.0, rng=rng, mode="rademacher") for _ in range(reps)]
    summarize("rademacher alpha=4.0", [r["err"] for r in res],
              f"init_corr_mean={statistics.mean(r['init_corr'] for r in res):.3f}")


if __name__ == "__main__":
    run()

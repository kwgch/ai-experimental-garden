"""exp225: double descent - interpolation peak, second descent floor.

Model: n=120, X_ij iid N(0,1), ||beta||^2=1, noise var sigma2=0.25.
Risk = ||beta_hat-beta||^2 (test x~N(0,I)).
Theory (finite n):
  p<n  OLS:        risk = sigma2 * p/(n-p-1)
  p>n  min-norm:   bias2 = 1-n/p, var = sigma2 * n/(p-n-1)
Alternative: classical U-shape (risk stays high for p>n), or benign
overfitting (risk -> 0 as p grows) even for isotropic design.
Robustness: noiseless (bias only), ridge at p=n, anisotropic spectrum
lambda_j ~ j^-2 (trace=p, signal in top coordinate, signal var 1).
Centre check: sample size n vs dimension p (gamma=p/n), mean/median/sd
split near the peak (heavy tail from small singular values).
"""
import sys

import numpy as np

N = 120
SIGMA2 = 0.25


def theory_risk(n, p, sigma2=SIGMA2):
    if p < n:
        return sigma2 * p / (n - p - 1)
    return (1 - n / p) + sigma2 * n / (p - n - 1)


def aniso_lambdas(p):
    j = np.arange(1, p + 1, dtype=float)
    lam = 1.0 / j ** 2
    return lam * (p / lam.sum())  # trace = p, as isotropic


def run_condition(n, p, trials, rng, sigma2=SIGMA2, ridge_alpha=None,
                  aniso=False):
    risk = np.empty(trials)
    bias2 = np.empty(trials)
    var2 = np.empty(trials)
    for t in range(trials):
        z = rng.standard_normal((n, p))
        if aniso:
            lam = aniso_lambdas(p)
            x = z * np.sqrt(lam)
            beta = np.zeros(p)
            beta[0] = 1.0 / np.sqrt(lam[0])  # signal variance = 1
            weight = lam
        else:
            x = z
            beta = np.full(p, 1.0 / np.sqrt(p))
            weight = np.ones(p)
        eps = np.sqrt(sigma2) * rng.standard_normal(n)
        y_sig = x @ beta

        def estimate(y):
            if ridge_alpha is not None:
                return np.linalg.solve(x.T @ x + ridge_alpha * np.eye(p),
                                       x.T @ y)
            if p <= n:
                return np.linalg.solve(x.T @ x, x.T @ y)
            return x.T @ np.linalg.solve(x @ x.T, y)

        bh = estimate(y_sig + eps)
        bh_sig = estimate(y_sig)
        bh_noise = estimate(eps)
        risk[t] = np.sum(weight * (bh - beta) ** 2)
        bias2[t] = np.sum(weight * (bh_sig - beta) ** 2)
        var2[t] = np.sum(weight * bh_noise ** 2)
    return {"risk": risk, "bias2": bias2, "var2": var2}


def report(label, d):
    r = d["risk"]
    se = r.std(ddof=1) / np.sqrt(len(r))
    print(f"{label}: risk mean={r.mean():.4f} (SE {se:.4f}) "
          f"median={np.median(r):.4f} sd={r.std(ddof=1):.4f} "
          f"bias2={d['bias2'].mean():.4f} var2={d['var2'].mean():.4f} "
          f"trials={len(r)}")
    return r.mean()


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    means = {}
    for p in (12, 60, 108, 132, 240, 600, 1200):
        trials = int((400 if p <= 240 else 200) * scale)
        d = run_condition(N, p, trials, np.random.default_rng(225000 + p))
        means[p] = report(f"gamma={p / N:.2f} p={p} theory={theory_risk(N, p):.4f}", d)
        if p in (132, 240):
            d2 = run_condition(N, p, trials, np.random.default_rng(225500 + p))
            report(f"  seed2 p={p}", d2)
    print(f"ratio risk(gamma1.1)/risk(gamma2)={means[132] / means[240]:.3f} "
          f"risk(gamma10)-risk(gamma2)={means[1200] - means[240]:.4f}")
    # ridge at the interpolation threshold p=n
    d = run_condition(N, N, int(400 * scale), np.random.default_rng(225900),
                      ridge_alpha=12.0)
    report("ridge p=n alpha=12", d)
    # anisotropic spectrum vs isotropic at same p
    d_iso = run_condition(N, 1000, int(200 * scale),
                          np.random.default_rng(2251000))
    m_iso = report(f"iso p=1000 theory={theory_risk(N, 1000):.4f}", d_iso)
    d_an = run_condition(N, 1000, int(200 * scale),
                         np.random.default_rng(2251001), aniso=True)
    m_an = report("aniso lambda~j^-2 p=1000", d_an)
    print(f"aniso/iso risk ratio={m_an / m_iso:.3f}")


if __name__ == "__main__":
    main()

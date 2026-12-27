"""Exp248: exact Wright-Fisher fixation vs diffusion / branching limits.

WF: next count ~ Binomial(n, p(1+s)/(1+s p)), p=x/n.  Fixation
probabilities solve the absorbing Markov chain linear system exactly.
Contrasts: diffusion u=(1-exp(-2 n s p))/(1-exp(-2 n s)), Moran
u=(1-(1+s)^-i)/(1-(1+s)^-n), Poisson branching survival (offspring
mean 1+s) q=exp((1+s)(q-1)), u=1-q.
"""
import math
import sys

import numpy as np


def wf_fixation_exact(s, n, i=1):
    """Exact fixation prob from i copies, via linear solve."""
    states = np.arange(1, n)
    p = states / n
    pp = p * (1.0 + s) / (1.0 + s * p)
    # transition matrix rows: Binomial(n, pp) pmf over 0..n
    ks = np.arange(0, n + 1)
    logc = np.array([math.lgamma(n + 1) - math.lgamma(k + 1)
                     - math.lgamma(n - k + 1) for k in ks])
    logpmf = (logc[None, :] + ks[None, :] * np.log(pp)[:, None]
              + (n - ks)[None, :] * np.log1p(-pp)[:, None])
    pmf = np.exp(logpmf)
    q = pmf[:, 1:n]
    b = pmf[:, n]
    u = np.linalg.solve(np.eye(n - 1) - q, b)
    return float(u[i - 1])


def diffusion(s, n, i=1):
    if s == 0:
        return i / n
    return (1 - math.exp(-2 * n * s * i / n)) / (1 - math.exp(-2 * n * s))


def moran(s, n, i=1):
    r = 1.0 + s
    return (1 - r ** -i) / (1 - r ** -n)


def branching_survival(s):
    """Poisson(1+s) Galton-Watson survival probability."""
    if s <= 0:
        return 0.0
    q = 0.5
    for _ in range(10000):
        q_new = math.exp((1 + s) * (q - 1))
        if abs(q_new - q) < 1e-15:
            q = q_new
            break
        q = q_new
    return 1 - q


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    ns = [25, 50, 100, 200, 400] if scale >= 1 else [25, 100]
    for s in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]:
        br = branching_survival(s)
        for n in ns:
            u = wf_fixation_exact(s, n)
            d = diffusion(s, n)
            m = moran(s, n)
            print(f"s={s} n={n}: u_exact={u:.6f} diffusion={d:.6f} "
                  f"ratio_diff={u/d:.4f} branching={br:.6f} "
                  f"diff_branch={u-br:+.6f} moran={m:.6f} "
                  f"ratio_moran={u/m:.4f}", flush=True)
    # neutral check + i dependence robustness
    print(f"neutral n=100 i=10 exact={wf_fixation_exact(0.0, 100, 10):.6f} "
          f"theory=0.1", flush=True)
    print(f"s=0.1 n=100 i=50 exact={wf_fixation_exact(0.1, 100, 50):.6f} "
          f"diffusion={diffusion(0.1, 100, 50):.6f}", flush=True)


if __name__ == "__main__":
    main()

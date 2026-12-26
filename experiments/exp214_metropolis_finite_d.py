"""exp214 (follow-up, Uncertainty213): optimal Metropolis acceptance
as a function of dimension d -> 0.234?
Centre check: d coordinates; acceptance bounded mean with chain-level
SE; ESJD per coordinate mean across chains. No heavy tail.
Alternatives: (i) optimal acceptance = 0.234 at every d,
(ii) non-monotone finite-d correction.
Robustness: product Laplace target (Fisher info 1 per coordinate,
same diffusion limit as Gaussian) at d=50, ell=2.38.
"""
import math
import sys

import numpy as np


def run_chains(d, ell, chains=192, steps=2000, burn=500, seed=1,
               target="gaussian"):
    rng = np.random.default_rng(seed)
    sd = ell / math.sqrt(d)
    if target == "gaussian":
        x = rng.normal(size=(chains, d))
    else:  # laplace scale 1
        x = rng.laplace(size=(chains, d))
    acc = np.zeros(chains)
    esjd = np.zeros(chains)
    kept = 0
    for t in range(steps):
        prop = x + rng.normal(size=(chains, d)) * sd
        if target == "gaussian":
            log_ratio = -0.5 * np.sum(prop ** 2 - x ** 2, axis=1)
        else:
            log_ratio = -np.sum(np.abs(prop) - np.abs(x), axis=1)
        accept = np.log(rng.random(chains)) < log_ratio
        jump2 = np.sum((prop - x) ** 2, axis=1) / d
        if t >= burn:
            kept += 1
            acc += accept
            esjd += np.where(accept, jump2, 0.0)
        x = np.where(accept[:, None], prop, x)
    return acc / kept, esjd / kept


def summarise(name, acc, esjd, d):
    a = acc.mean(); a_se = acc.std(ddof=1) / math.sqrt(len(acc))
    h = esjd.mean() * d; h_se = esjd.std(ddof=1) / math.sqrt(len(esjd)) * d
    print(f"{name}: acc={a:.4f} (chainSE {a_se:.4f}) h={h:.4f} "
          f"(chainSE {h_se:.4f})")
    return a, h


def quad_argmax(ells, hs, accs):
    """Quadratic fit of h vs log(ell); return ell*, h*, acc interpolated."""
    # local 3-point quadratic around grid max (global fit is biased by
    # the asymmetric h curve; caught in smoke run)
    i = int(np.argmax(hs))
    lo, hi = max(0, i - 1), min(len(ells), i + 2)
    ells, hs, accs = ells[lo:hi], hs[lo:hi], accs[lo:hi]
    le = np.log(np.array(ells))
    coef = np.polyfit(le, hs, 2)
    if coef[0] >= 0:
        i = int(np.argmax(hs))
        return ells[i], hs[i], accs[i]
    le_star = -coef[1] / (2 * coef[0])
    le_star = min(max(le_star, le.min()), le.max())
    h_star = np.polyval(coef, le_star)
    acc_star = float(np.interp(le_star, le, accs))
    return math.exp(le_star), h_star, acc_star


def main():
    smoke = "--smoke" in sys.argv
    steps = 700 if smoke else 2000
    ells = (1.2, 1.6, 2.0, 2.38, 2.8, 3.4, 4.2)
    print(f"exp214 Metropolis finite-d steps={steps} burn=500 ells={ells}")
    opt = {}
    for d in (5, 20, 100, 500):
        chains = 96 if d == 500 else 192
        accs, hs = [], []
        for ell in ells:
            acc, esjd = run_chains(d, ell, chains=chains, steps=steps,
                                   seed=10000 + d * 100 + int(ell * 100))
            a, h = summarise(f"  d={d} ell={ell}", acc, esjd, d)
            accs.append(a); hs.append(h)
        ell_star, h_star, acc_star = quad_argmax(ells, hs, accs)
        opt[d] = acc_star
        print(f"d={d}: ell*={ell_star:.3f} h_max={h_star:.4f} "
              f"acc*={acc_star:.4f}")
    print(f"acc* sequence d5/20/100/500 = "
          f"{opt[5]:.4f}/{opt[20]:.4f}/{opt[100]:.4f}/{opt[500]:.4f}")
    # Laplace robustness
    acc, esjd = run_chains(50, 2.38, steps=steps, seed=4242,
                           target="laplace")
    summarise("  d=50 Laplace ell=2.38", acc, esjd, 50)
    acc, esjd = run_chains(50, 2.38, steps=steps, seed=4243,
                           target="gaussian")
    summarise("  d=50 Gaussian ell=2.38 (control)", acc, esjd, 50)


if __name__ == "__main__":
    main()

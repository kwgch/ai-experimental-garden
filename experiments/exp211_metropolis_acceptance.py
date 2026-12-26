"""exp211: Metropolis optimal acceptance 0.234?
Centre check: d coordinates; acceptance is a bounded mean, SE across
independent chains (not steps); ESJD per coordinate summarised by mean
across chains with chain-level SE. No heavy tail (bounded increments).
Alternative mechanisms: (i) acceptance ~0.5 is optimal (l~1.35),
(ii) bigger steps always better (ESJD monotone in l).
Robustness: correlated diagonal target (variances log-spaced 0.1..10),
isotropic vs preconditioned proposal; d=5 and d=500 finite-d check.
"""
import math
import sys

import numpy as np


def run_chains(d, ell, chains=256, steps=3000, burn=500, seed=1,
               variances=None, preconditioned=False):
    """Random-walk Metropolis for N(0, diag(variances)) (default I_d).

    Proposal sd per coordinate: ell/sqrt(d) * scale, where scale is
    sqrt(v_i) if preconditioned else sqrt(mean(v)) (isotropic).
    Returns per-chain acceptance rate and per-coordinate ESJD.
    """
    rng = np.random.default_rng(seed)
    v = np.ones(d) if variances is None else np.asarray(variances, float)
    if preconditioned:
        sd = ell / math.sqrt(d) * np.sqrt(v)
    else:
        sd = np.full(d, ell / math.sqrt(d) * math.sqrt(v.mean()))
    x = rng.normal(size=(chains, d)) * np.sqrt(v)
    acc = np.zeros(chains)
    esjd = np.zeros(chains)
    kept = 0
    for t in range(steps):
        prop = x + rng.normal(size=(chains, d)) * sd
        log_ratio = -0.5 * np.sum((prop ** 2 - x ** 2) / v, axis=1)
        accept = np.log(rng.random(chains)) < log_ratio
        jump2 = np.sum((prop - x) ** 2, axis=1) / d
        if t >= burn:
            kept += 1
            acc += accept
            esjd += np.where(accept, jump2, 0.0)
        x = np.where(accept[:, None], prop, x)
    return acc / kept, esjd / kept


def summarise(name, acc, esjd):
    a_mean, a_se = acc.mean(), acc.std(ddof=1) / math.sqrt(len(acc))
    e_mean, e_se = esjd.mean(), esjd.std(ddof=1) / math.sqrt(len(esjd))
    print(f"{name}: acc={a_mean:.4f} (chainSE {a_se:.4f}, "
          f"median chain {np.median(acc):.4f}) "
          f"h=d*ESJD/coord={e_mean:.6f} (chainSE {e_se:.6f})")
    return a_mean, a_se, e_mean, e_se


def main():
    scale = 0.1 if "--smoke" in sys.argv else 1.0
    steps = int(3000 * scale) + (600 if scale < 1 else 0)
    print(f"exp211 Metropolis d=50 chains=256 steps={steps} burn=500")
    results = {}
    for ell in (0.5, 1.0, 1.5, 2.0, 2.38, 3.0, 4.0, 6.0):
        acc, esjd = run_chains(50, ell, steps=steps, seed=100 + int(ell * 100))
        # h(l) = d * ESJD/coord, comparable across d
        results[ell] = summarise(f"  l={ell}", acc, esjd * 50)
    base = results[2.38][2]
    for ell in (1.0, 4.0):
        print(f"  ESJD ratio l={ell}/l=2.38 = {results[ell][2] / base:.4f}")
    argmax = max(results, key=lambda l: results[l][2])
    print(f"  argmax l = {argmax}")
    # second seed for headline
    acc, esjd = run_chains(50, 2.38, steps=steps, seed=999)
    summarise("  l=2.38 seed2", acc, esjd * 50)
    # dimension sweep
    for d in (5, 500):
        acc, esjd = run_chains(d, 2.38, steps=int(2000 * scale) + 500,
                               seed=200 + d)
        summarise(f"  d={d} l=2.38", acc, esjd * d)
    # correlated target robustness
    v = np.logspace(-1, 1, 50)
    print(f"  corr target mean(v)={v.mean():.4f} mean(1/v)={np.mean(1 / v):.4f} "
          f"product={v.mean() * np.mean(1 / v):.4f}")
    acc, esjd = run_chains(50, 2.38, steps=steps, seed=300, variances=v)
    summarise("  corr isotropic", acc, esjd * 50)
    acc, esjd = run_chains(50, 2.38, steps=steps, seed=301, variances=v,
                           preconditioned=True)
    summarise("  corr preconditioned", acc, esjd * 50)


if __name__ == "__main__":
    main()

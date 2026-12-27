"""exp273: AMS sketch for F2 = sum f_i^2.

X = sum s_i f_i with Rademacher signs, estimate X^2.
Var(X^2) = 2 (F2^2 - F4), so relative sd = sqrt(2 (1 - F4/F2^2)).
Uniform frequencies: rel sd ~ sqrt(2), median ~ 0.455 (chi2_1).
One heavy hitter: F4/F2^2 -> 1 and the estimate concentrates.
Alternative mechanism: Gaussian projections give X ~ N(0, F2) exactly,
so X^2/F2 ~ chi2_1 regardless of heaviness.
Robustness: biased signs, median aggregation.
"""
import sys

import numpy as np


def rel_sd_theory(f):
    f = np.asarray(f, dtype=np.float64)
    f2 = float((f ** 2).sum())
    f4 = float((f ** 4).sum())
    return float(np.sqrt(2.0 * (1.0 - f4 / f2 ** 2)))


def direct_estimates(rng, f, trials):
    """Genuine sign-matrix simulation (small sizes / validation)."""
    f = np.asarray(f, dtype=np.float64)
    signs = rng.choice([-1.0, 1.0], size=(trials, len(f)))
    x = signs @ f
    return x ** 2 / float((f ** 2).sum())


def summarize(est):
    est = np.asarray(est, dtype=np.float64)
    return {
        "mean": float(est.mean()),
        "se": float(est.std() / np.sqrt(len(est))),
        "median": float(np.median(est)),
        "sd": float(est.std()),
        "q10": float(np.quantile(est, 0.10)),
        "q90": float(np.quantile(est, 0.90)),
    }


def zipf_freq(items, total, alpha):
    w = 1.0 / np.arange(1, items + 1, dtype=np.float64) ** alpha
    f = np.maximum(1, np.round(total * w / w.sum())).astype(np.float64)
    return f


def zipf_estimates(rng, f, trials, chunk=2000):
    f2 = float((f ** 2).sum())
    out = []
    done = 0
    while done < trials:
        t = min(chunk, trials - done)
        signs = rng.choice([-1.0, 1.0], size=(t, len(f)))
        out.append((signs @ f) ** 2 / f2)
        done += t
    return np.concatenate(out)


def run(trials, seed):
    rng = np.random.default_rng(seed)
    n = 10000
    # uniform: X = 2*Bin(n, 1/2) - n exactly; F2 = n
    x = 2.0 * rng.binomial(n, 0.5, size=trials) - n
    uniform = summarize(x ** 2 / n)
    # k=100 averaged sketches (binomial per sketch)
    xb = 2.0 * rng.binomial(n, 0.5, size=(trials, 100)) - n
    avg100 = summarize((xb ** 2 / n).mean(axis=1))
    # median of 101 sketches
    xm = 2.0 * rng.binomial(n, 0.5, size=(trials, 101)) - n
    med101 = summarize(np.median(xm ** 2 / n, axis=1))
    # heavy: f_max = 10000 plus n singles; F2 = 10000^2 + n
    f2_heavy = 10000.0 ** 2 + n
    sgn = rng.choice([-1.0, 1.0], size=trials)
    xh = sgn * 10000.0 + (2.0 * rng.binomial(n, 0.5, size=trials) - n)
    heavy = summarize(xh ** 2 / f2_heavy)
    # Gaussian projection, heavy: X = 10000 g0 + sqrt(n) g1 exactly
    xg = 10000.0 * rng.standard_normal(trials) + np.sqrt(n) * rng.standard_normal(trials)
    gauss_heavy = summarize(xg ** 2 / f2_heavy)
    # biased signs p=0.6, uniform
    xbias = 2.0 * rng.binomial(n, 0.6, size=trials) - n
    biased = summarize(xbias ** 2 / n)
    out = {
        "uniform": uniform,
        "avg100": avg100,
        "med101": med101,
        "heavy": heavy,
        "gauss_heavy": gauss_heavy,
        "biased_p06": biased,
        "theory_rel_sd_uniform": rel_sd_theory(np.ones(n)),
        "theory_rel_sd_heavy": rel_sd_theory(np.concatenate([[10000.0], np.ones(n)])),
    }
    for alpha in (1.0, 2.0):
        f = zipf_freq(20000, 200000, alpha)
        est = zipf_estimates(rng, f, trials)
        s = summarize(est)
        s["theory_rel_sd"] = rel_sd_theory(f)
        s["f2"] = float((f ** 2).sum())
        s["fmax"] = float(f.max())
        out[f"zipf_alpha{alpha}"] = s
    return out


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        r = run(500, 1)
        for k, v in r.items():
            print("smoke", k, v)
        rng = np.random.default_rng(2)
        print("smoke direct small", summarize(direct_estimates(rng, np.ones(50), 2000)))
        return
    for seed in (273, 1273):
        r = run(20000, seed)
        for k, v in r.items():
            print(f"seed={seed}", k, v, flush=True)


if __name__ == "__main__":
    main()

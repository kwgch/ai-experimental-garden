"""Exp039 (follow-up, Uncertainty 44): arcsine law for other functionals.

Simple symmetric walk n=10000, 20000 trials (numpy, chunked):
argmax/n, argmin/n, argmax|S|/n. Robustness: Gaussian increments.
Theory: argmax of Brownian motion is arcsine distributed,
F(x) = (2/pi) asin(sqrt(x)); mid [0.4,0.6] = 0.128, >0.9 = 0.205.
"""
import math


def arcsine_cdf(x):
    return 2.0 / math.pi * math.asin(math.sqrt(x))


def run(n, trials, seed, kind="simple"):
    import numpy as np
    rng = np.random.default_rng(seed)
    argmax, argmin, argabs = [], [], []
    done = 0
    while done < trials:
        m = min(1000, trials - done)
        if kind == "gauss":
            steps = rng.standard_normal((m, n))
        else:
            steps = np.where(rng.random((m, n)) < 0.5, 1.0, -1.0)
        s = np.cumsum(steps, axis=1)
        argmax.extend((np.argmax(s, axis=1) + 1) / n)
        argmin.extend((np.argmin(s, axis=1) + 1) / n)
        argabs.extend((np.argmax(np.abs(s), axis=1) + 1) / n)
        done += m

    def stats(vals):
        mid = sum(0.4 <= v <= 0.6 for v in vals) / trials
        hi = sum(v > 0.9 for v in vals) / trials
        lo = sum(v < 0.1 for v in vals) / trials
        mean = sum(vals) / trials
        return {"mid": mid, "hi": hi, "lo": lo, "mean": mean,
                "se_mid": math.sqrt(mid * (1 - mid) / trials)}

    return {"argmax": stats(argmax), "argmin": stats(argmin),
            "argabs": stats(argabs)}


def main():
    print("theory arcsine mid", round(arcsine_cdf(0.6) - arcsine_cdf(0.4), 4),
          "hi", round(1 - arcsine_cdf(0.9), 4))
    for label, kw in [("simple", {}), ("gauss", {"kind": "gauss"})]:
        r = run(10000, 20000, 3901, **kw)
        for name, st in r.items():
            print(label, name, {k: round(v, 4) for k, v in st.items()})


if __name__ == "__main__":
    main()

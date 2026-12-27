"""exp271: continued-fraction partial quotients via the Gauss map.

P(a=k)=log2((k+1)^2/(k(k+2))), P(a>k)=log2((k+2)/(k+1)) ~ 1/(k ln2).
Arithmetic mean diverges (truncated mean ~ (ln N)/ln2), geometric mean
converges to Khinchin's constant 2.685..., median is 2.
Alternative mechanism: iid geometric digits with matched P(a=1) have
finite mean and log-scale maximum.
"""
import sys
import numpy as np

KHINCHIN = 2.6854520010


def gauss_digits(rng, orbits, steps, burn=50, invariant=False):
    if invariant:
        # sample from density 1/((1+x) ln2) on (0,1): x = 2^U - 1
        x = np.power(2.0, rng.random(orbits)) - 1.0
    else:
        x = rng.random(orbits)
    x = np.clip(x, 1e-300, 1 - 1e-16)
    for _ in range(burn):
        x = np.mod(1.0 / x, 1.0)
        x = np.clip(x, 1e-300, 1 - 1e-16)
    digits = np.empty((orbits, steps), dtype=np.float64)
    for t in range(steps):
        inv = 1.0 / x
        a = np.floor(inv)
        digits[:, t] = a
        x = inv - a
        x = np.clip(x, 1e-300, 1 - 1e-16)
    return digits


def summarize(digits):
    flat = digits.ravel()
    return {
        "n_digits": int(flat.size),
        "p1": float(np.mean(flat == 1)),
        "median": float(np.median(flat)),
        "q90": float(np.quantile(flat, 0.90)),
        "q99": float(np.quantile(flat, 0.99)),
        "mean": float(np.mean(flat)),
        "geomean": float(np.exp(np.mean(np.log(flat)))),
        "max": float(np.max(flat)),
    }


def growth(rng, orbits, steps):
    d = gauss_digits(rng, orbits, steps)
    out = {}
    for n in (100, 1000, 10000, steps):
        if n > steps:
            continue
        sub = d[:, :n]
        means = sub.mean(axis=1)
        out[f"mean_median_N{n}"] = float(np.median(means))
        out[f"mean_mean_N{n}"] = float(np.mean(means))
    means = d.mean(axis=1)
    maxima = d.max(axis=1)
    sums = d.sum(axis=1)
    out.update({
        "orbits": orbits, "steps": steps,
        "mean_median": float(np.median(means)),
        "mean_q10": float(np.quantile(means, 0.10)),
        "mean_q90": float(np.quantile(means, 0.90)),
        "max_over_N_median": float(np.median(maxima) / steps),
        "max_over_N_q10": float(np.quantile(maxima, 0.10) / steps),
        "max_over_N_q90": float(np.quantile(maxima, 0.90) / steps),
        "max_over_sum_median": float(np.median(maxima / sums)),
        "geomean_median": float(np.median(np.exp(np.log(d).mean(axis=1)))),
    })
    return out


def geometric_alt(rng, orbits, steps):
    p = np.log2(4.0 / 3.0)
    d = rng.geometric(p, size=(orbits, steps)).astype(np.float64)
    return {"p": float(p), "mean": float(d.mean()),
            "median": float(np.median(d)),
            "max_median": float(np.median(d.max(axis=1))),
            "geomean": float(np.exp(np.log(d).mean()))}


def main():
    smoke = "--smoke" in sys.argv
    if smoke:
        rng = np.random.default_rng(1)
        print("smoke dist", summarize(gauss_digits(rng, 200, 500)))
        print("smoke growth", growth(np.random.default_rng(2), 20, 2000))
        return
    rng = np.random.default_rng(271)
    print("dist uniform-start", summarize(gauss_digits(rng, 2000, 5000)), flush=True)
    print("dist alt-seed", summarize(gauss_digits(np.random.default_rng(1271), 2000, 5000)), flush=True)
    print("dist invariant-start", summarize(gauss_digits(np.random.default_rng(2271), 2000, 5000, invariant=True)), flush=True)
    print("growth", growth(np.random.default_rng(3271), 200, 100000), flush=True)
    print("growth alt-seed", growth(np.random.default_rng(4271), 200, 100000), flush=True)
    print("geometric alt", geometric_alt(np.random.default_rng(5271), 200, 100000), flush=True)
    print("theory p1", np.log2(4/3), "khinchin", KHINCHIN)


if __name__ == "__main__":
    main()

"""Experiment 024: power of two choices load balancing.

n bins, m=n balls. Each ball picks d bins uniformly at random
(with replacement) and goes to a least-loaded one (ties: first pick).
Compare d=1,2,3 on max load, empty fraction, load variance, and the
within-d=1 correlation between empty fraction and max load.
Fluid-limit anchors: d=2 empty fraction 1-tanh(1); d=1 empty e^-1.
"""
import math
import random
import statistics


def run_trial(n, m, d, rng):
    loads = [0] * n
    for _ in range(m):
        best = rng.randrange(n)
        for _ in range(d - 1):
            c = rng.randrange(n)
            if loads[c] < loads[best]:
                best = c
        loads[best] += 1
    return loads


def metrics(loads):
    n = len(loads)
    mean = sum(loads) / n
    var = sum((x - mean) ** 2 for x in loads) / n
    return {
        "max": max(loads),
        "empty_frac": sum(1 for x in loads if x == 0) / n,
        "var": var,
        "mean": mean,
        "frac_ge2": sum(1 for x in loads if x >= 2) / n,
        "frac_ge3": sum(1 for x in loads if x >= 3) / n,
    }


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx)
                    * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def fluid_empty(d, t=1.0, steps=200000):
    """Integrate du/dt = -(1-(1-u)^d), u(0)=1, by RK4."""
    u, h = 1.0, t / steps
    def f(u):
        return -(1.0 - (1.0 - u) ** d)
    for _ in range(steps):
        k1 = f(u); k2 = f(u + h * k1 / 2); k3 = f(u + h * k2 / 2); k4 = f(u + h * k3)
        u += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return u


def run(n=10000, trials=200, seed=20261224):
    out = {}
    for d in (1, 2, 3):
        rng = random.Random(seed + d)
        ms = [metrics(run_trial(n, n, d, rng)) for _ in range(trials)]
        out[d] = {
            "max_median": statistics.median(x["max"] for x in ms),
            "max_mean": statistics.fmean(x["max"] for x in ms),
            "max_dist": {k: sum(1 for x in ms if x["max"] == k)
                         for k in sorted({x["max"] for x in ms})},
            "empty_mean": statistics.fmean(x["empty_frac"] for x in ms),
            "empty_sd": statistics.pstdev(x["empty_frac"] for x in ms),
            "var_mean": statistics.fmean(x["var"] for x in ms),
            "frac_ge2": statistics.fmean(x["frac_ge2"] for x in ms),
            "frac_ge3": statistics.fmean(x["frac_ge3"] for x in ms),
            "spearman_empty_max": spearman(
                [x["empty_frac"] for x in ms], [x["max"] for x in ms]),
        }
    out["var_ratio_2_1"] = out[2]["var_mean"] / out[1]["var_mean"]
    return out


def main():
    for seed in (20261224, 20261225):
        r = run(seed=seed)
        print(f"seed={seed}")
        for d in (1, 2, 3):
            x = r[d]
            print(f" d={d} max_median={x['max_median']} max_mean={x['max_mean']:.3f} "
                  f"max_dist={x['max_dist']} empty={x['empty_mean']:.4f}"
                  f"(sd {x['empty_sd']:.4f}) var={x['var_mean']:.4f} "
                  f"ge2={x['frac_ge2']:.4f} ge3={x['frac_ge3']:.4f} "
                  f"spearman_empty_max={x['spearman_empty_max']:.3f}")
        print(f" var_ratio_2_1={r['var_ratio_2_1']:.4f}")
    print(f"fluid empty: d1={fluid_empty(1):.4f} (e^-1={math.exp(-1):.4f}) "
          f"d2={fluid_empty(2):.4f} (1-tanh1={1-math.tanh(1):.4f}) "
          f"d3={fluid_empty(3):.4f}")


if __name__ == "__main__":
    main()

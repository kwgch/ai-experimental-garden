#!/usr/bin/env python3
"""Fiber bundle model, equal load sharing (ELS).

Thresholds sorted x[0..N-1]. Under quasistatic load control, a burst
starting with k broken fibers needs total load F=(N-k)*x[k]; at fixed F
the cascade continues while h[j]=(N-j)*x[j] <= F. Hence bursts are the
gaps between successive record positions of h, the catastrophic burst
starts at argmax(h), and f_c = max(h)/N. See tests for a brute-force
cascade cross-check of the record method.
"""
import json
import numpy as np


def thresholds(rng, n, dist="uniform", m=2.0):
    u = rng.random(n)
    if dist == "uniform":
        return u
    if dist == "weibull":
        return (-np.log1p(-u)) ** (1.0 / m)
    raise ValueError(dist)


def bursts_from_sorted(x):
    """Return (record positions, h) for sorted thresholds x."""
    n = len(x)
    h = (n - np.arange(n)) * x
    cummax = np.maximum.accumulate(h)
    rec = np.flatnonzero(h >= cummax)  # ties have measure zero
    return rec, h


def one_run(rng, n, dist="uniform", m=2.0):
    x = np.sort(thresholds(rng, n, dist, m))
    rec, h = bursts_from_sorted(x)
    kcrit = int(rec[-1])
    sizes = np.diff(np.append(rec, n))  # last entry = final burst
    pre = sizes[:-1]
    return {
        "fc": float(h[kcrit] / n),
        "broken_frac": kcrit / n,
        "final_frac": float(sizes[-1] / n),
        "series_fc": float(x[0]),
        "n_bursts": len(sizes),
        "pre_sizes": pre,
    }


def simulate(n, reps, seed=723, dist="uniform", m=2.0):
    rng = np.random.default_rng(seed)
    fc, bf, ff, sf, nb = [], [], [], [], []
    all_pre = []
    max_pre = []
    for _ in range(reps):
        r = one_run(rng, n, dist, m)
        fc.append(r["fc"]); bf.append(r["broken_frac"])
        ff.append(r["final_frac"]); sf.append(r["series_fc"])
        nb.append(r["n_bursts"])
        all_pre.append(r["pre_sizes"])
        max_pre.append(int(r["pre_sizes"].max()) if len(r["pre_sizes"]) else 0)
    pre = np.concatenate(all_pre) if all_pre else np.array([0])
    fc = np.array(fc)
    out = {
        "n": n, "reps": reps, "dist": dist, "m": m,
        "fc_mean": float(fc.mean()), "fc_median": float(np.median(fc)),
        "fc_sd": float(fc.std(ddof=1)) if reps > 1 else 0.0,
        "fc_se": float(fc.std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0,
        "broken_frac_mean": float(np.mean(bf)),
        "broken_frac_median": float(np.median(bf)),
        "final_frac_mean": float(np.mean(ff)),
        "series_fc_mean": float(np.mean(sf)),
        "bursts_per_n": float(np.mean(nb) / n),
        "burst_mean": float(pre.mean()), "burst_median": float(np.median(pre)),
        "burst_frac1": float(np.mean(pre == 1)),
        "burst_p_ge10": float(np.mean(pre >= 10)),
        "burst_p_ge100": float(np.mean(pre >= 100)),
        "max_pre_mean": float(np.mean(max_pre)),
        "max_pre_median": float(np.median(max_pre)),
    }
    out["tail_ratio_100_10"] = (out["burst_p_ge100"] / out["burst_p_ge10"]
                                if out["burst_p_ge10"] > 0 else None)
    return out


def constitutive(dist="uniform", m=2.0):
    """Known-answer maxima of f(x)=x*P(threshold>x)."""
    if dist == "uniform":
        return {"x_c": 0.5, "fc": 0.25, "broken": 0.5}
    x = (1.0 / m) ** (1.0 / m)
    return {"x_c": x, "fc": x * np.exp(-1.0 / m),
            "broken": 1.0 - np.exp(-1.0 / m)}


if __name__ == "__main__":
    print(json.dumps({"theory_uniform": constitutive()}, default=float))
    print(json.dumps(simulate(200000, 200, seed=723)))
    print(json.dumps({"theory_weibull2": constitutive("weibull", 2.0)},
                     default=float))
    print(json.dumps(simulate(200000, 200, seed=724, dist="weibull", m=2.0)))

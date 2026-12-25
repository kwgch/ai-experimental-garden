#!/usr/bin/env python3
"""Follow-up 104 (Uncertainty 105): when was the Apollonian max node born?

Random Apollonian triangulation (exp100).  Exact degree law (review
finding): p_d = 24/(d(d+1)(d+2)) for d>=3, so P(d>=k) = 12/(k(k+1)).
Degree growth is a Yule process in log time: d_i ~ sqrt(N/s_i) * W_i
for a node born at step s_i.  The max-degree node should therefore be
an early-born node whose multiplicative fluctuation W_i won the race;
this measures the birth index of the argmax, how often an initial
triangle node wins, and checks the exact degree fractions.
"""
import argparse
import json
import math
import random
import statistics


def simulate(n_target, seed):
    rng = random.Random(seed)
    degrees = [2, 2, 2]
    faces = [(0, 1, 2)]
    while len(degrees) < n_target:
        i = rng.randrange(len(faces))
        a, b, c = faces[i]
        new = len(degrees)
        degrees.append(3)
        for v in (a, b, c):
            degrees[v] += 1
        faces[i] = (a, b, new)
        faces.append((b, c, new))
        faces.append((c, a, new))
    n = len(degrees)
    argmax = max(range(n), key=lambda i: degrees[i])
    frac = lambda pred: sum(1 for d in degrees if pred(d)) / n
    return {"n": n, "max_deg": degrees[argmax], "argmax_birth": argmax,
            "frac_deg4": frac(lambda d: d == 4),
            "frac_deg5": frac(lambda d: d == 5),
            "frac_ge10": frac(lambda d: d >= 10),
            "frac_ge50": frac(lambda d: d >= 50),
            "mean_deg": sum(degrees) / n, "faces": len(faces)}


def exact_p(d):
    return 24.0 / (d * (d + 1) * (d + 2))


def exact_ge(k):
    return 12.0 / (k * (k + 1))


def aggregate(n_target, trials, seed):
    rows = [simulate(n_target, seed + i) for i in range(trials)]
    births = sorted(r["argmax_birth"] for r in rows)
    out = {"n": n_target, "trials": trials, "seed": seed}
    for key in ("max_deg", "frac_deg4", "frac_deg5", "frac_ge10",
                "frac_ge50", "mean_deg"):
        vals = [r[key] for r in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        out[key] = mean
        out[key + "_se"] = math.sqrt(var / len(vals))
    out["max_over_sqrt_n"] = out["max_deg"] / math.sqrt(n_target)
    out["tail_const_50"] = out["frac_ge50"] * 2500.0
    out["argmax_birth_median"] = statistics.median(births)
    out["argmax_birth_q25"] = births[len(births) // 4]
    out["argmax_birth_q75"] = births[3 * len(births) // 4]
    out["argmax_birth_mean"] = sum(births) / len(births)
    out["p_argmax_initial"] = sum(1 for b in births if b <= 2) / len(births)
    out["p_argmax_birth_gt1000"] = sum(1 for b in births if b > 1000) / len(births)
    out["p_argmax_birth_gt100"] = sum(1 for b in births if b > 100) / len(births)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(500, 5, seed=1)))
        return
    print(json.dumps(aggregate(20000, 300, seed=20261291)), flush=True)
    print(json.dumps(aggregate(20000, 100, seed=777301)), flush=True)


if __name__ == "__main__":
    main()

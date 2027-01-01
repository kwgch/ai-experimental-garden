#!/usr/bin/env python3
"""Kingman coalescent: TMRCA / total length / external branches (exp719).

Time units: each pair of lineages merges at rate 1, so with k lineages
the waiting time is Exp(C(k,2)). External branch of a leaf ends at its
first merge. Alternative mechanism: Yule pure-birth tree height.
"""
import json
import math
import random
import statistics


def simulate_one(n, rng):
    external = [True] * n          # lineage is a single untouched leaf?
    e = n                          # number of external lineages
    t = 0.0
    total = 0.0                    # integral k dt
    ext_total = 0.0                # integral e dt
    leaf_durations = []
    t2 = None
    rand = rng.random
    for k in range(n, 1, -1):
        lam = k * (k - 1) / 2.0
        dt = -math.log(1.0 - rand()) / lam
        t += dt
        total += k * dt
        ext_total += e * dt
        if k == 2:
            t2 = dt
        i = rng.randrange(k)
        j = rng.randrange(k - 1)
        if j >= i:
            j += 1
        for idx in (i, j):
            if external[idx]:
                leaf_durations.append(t)
                e -= 1
        # merge i,j into one internal lineage (swap-remove j, then i)
        hi, lo = max(i, j), min(i, j)
        external[hi] = external[-1]
        external.pop()
        external[lo] = False
    return {
        "tmrca": t,
        "t2": t2,
        "total": total,
        "ext_total": ext_total,
        "leaf_durations": leaf_durations,
        "max_ext": max(leaf_durations),
        "leaf_median": statistics.median(leaf_durations),
        "frac_leaf_gt_001": sum(1 for d in leaf_durations if d > 0.01) / n,
    }


def yule_height(n, rng):
    """Height of Yule pure-birth tree with n tips: sum_{k=1}^{n-1} Exp(k)."""
    return sum(-math.log(1.0 - rng.random()) / k for k in range(1, n))


def agg(values):
    m = statistics.fmean(values)
    sd = statistics.pstdev(values)
    return {
        "mean": round(m, 6),
        "median": round(statistics.median(values), 6),
        "sd": round(sd, 6),
        "se_mean": round(sd / math.sqrt(len(values)), 6),
    }


def run(n, reps, seed):
    rng = random.Random(seed)
    rows = [simulate_one(n, rng) for _ in range(reps)]
    out = {"n": n, "reps": reps}
    for key in ("tmrca", "total", "ext_total", "max_ext", "leaf_median",
                "frac_leaf_gt_001"):
        out[key] = agg([r[key] for r in rows])
    out["p_tmrca_gt4"] = round(
        sum(1 for r in rows if r["tmrca"] > 4) / reps, 6)
    out["p_t2_gt_rest"] = round(
        sum(1 for r in rows if r["t2"] > r["tmrca"] - r["t2"]) / reps, 6)
    out["t2_ratio"] = agg([r["t2"] / r["tmrca"] for r in rows])
    print(json.dumps(out), flush=True)
    return out


def main():
    run(1000, 10000, 719)
    run(100, 10000, 7191)          # robustness: smaller sample
    rng = random.Random(7192)
    heights = [yule_height(1000, rng) for _ in range(5000)]
    print(json.dumps({"yule_n1000_reps5000": agg(heights)}), flush=True)


if __name__ == "__main__":
    main()

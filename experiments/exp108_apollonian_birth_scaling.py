#!/usr/bin/env python3
"""Follow-up 108 (Uncertainty 109): does the Apollonian argmax birth index
stay on small integers as N grows, or spread like log N?

Same definition as exp104: initial triangle degrees (2,2,2), uniform random
face subdivision, argmax ties broken toward the oldest node (tie rate is
measured so that bias can be judged).  Theory: d_i ~ sqrt(N/s_i) * W_i, so
the argmax birth s_i should converge in distribution to a finite integer.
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
        degrees[a] += 1
        degrees[b] += 1
        degrees[c] += 1
        faces[i] = (a, b, new)
        faces.append((b, c, new))
        faces.append((c, a, new))
    max_deg = max(degrees)
    argmax = degrees.index(max_deg)  # oldest wins ties
    ties = sum(1 for d in degrees if d == max_deg)
    return {"max_deg": max_deg, "argmax_birth": argmax, "ties": ties,
            "faces": len(faces), "mean_deg": sum(degrees) / len(degrees)}


def aggregate(n_target, trials, seed):
    rows = [simulate(n_target, seed + i) for i in range(trials)]
    births = sorted(r["argmax_birth"] for r in rows)
    max_degs = [r["max_deg"] for r in rows]
    mean_max = sum(max_degs) / trials
    var_max = sum((v - mean_max) ** 2 for v in max_degs) / (trials - 1)
    return {
        "n": n_target, "trials": trials, "seed": seed,
        "birth_median": statistics.median(births),
        "birth_q25": births[len(births) // 4],
        "birth_q75": births[3 * len(births) // 4],
        "birth_q90": births[int(0.9 * len(births))],
        "birth_mean": sum(births) / len(births),
        "p_birth_initial": sum(1 for b in births if b <= 2) / len(births),
        "p_birth_gt100": sum(1 for b in births if b > 100) / len(births),
        "p_birth_gt1000": sum(1 for b in births if b > 1000) / len(births),
        "max_deg_mean": mean_max,
        "max_deg_se": math.sqrt(var_max / trials),
        "max_over_sqrt_n": mean_max / math.sqrt(n_target),
        "p_tie": sum(1 for r in rows if r["ties"] > 1) / trials,
        "mean_deg": sum(r["mean_deg"] for r in rows) / trials,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(500, 5, seed=1)))
        return
    for spec in [(2000, 800, 20261231), (20000, 400, 20261301),
                 (200000, 200, 20261311), (20000, 200, 777501)]:
        print(json.dumps(aggregate(*spec)), flush=True)


if __name__ == "__main__":
    main()

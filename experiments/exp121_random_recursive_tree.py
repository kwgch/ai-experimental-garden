#!/usr/bin/env python3
"""Experiment 121: random recursive tree height vs typical depth.

Uniform attachment: node i attaches to a uniform earlier node.
Typical (last-node) depth ~ log n, height ~ e log n - 1.5 log log n.
Alternative: height is a small constant multiple of typical depth.
Robustness: plane-oriented recursive tree (weight = children + 1),
which biases attachment to older nodes and should make the tree shallower.
"""
import argparse, json, math, random


def rrt_stats(n, rng):
    depth = [0] * n
    degree = [0] * n
    height = 0
    rand = rng.random
    for i in range(1, n):
        p = int(rand() * i)
        d = depth[p] + 1
        depth[i] = d
        if d > height:
            height = d
        degree[p] += 1
        degree[i] += 1
    maxdeg = max(degree)
    argmax = degree.index(maxdeg)  # earliest node attaining max degree
    return {"height": height, "depth_last": depth[n - 1],
            "root_degree": degree[0], "max_degree": maxdeg,
            "argmax_is_root": 1 if argmax == 0 else 0,
            "argmax_birth": argmax + 1}


def port_height(n, rng):
    # Slots: each node appears (children + 1) times. Choosing a uniform
    # slot gives attachment probability proportional to children + 1.
    depth = [0] * n
    slots = [0]
    height = 0
    rand = rng.random
    for i in range(1, n):
        p = slots[int(rand() * len(slots))]
        d = depth[p] + 1
        depth[i] = d
        if d > height:
            height = d
        slots.append(p)
        slots.append(i)
    return height


def summarize(vals):
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / max(1, len(vals) - 1)
    return {"mean": m, "sd": math.sqrt(var),
            "se": math.sqrt(var / len(vals)), "trials": len(vals)}


def run_rrt(n, trials, seed):
    rng = random.Random(seed)
    rows = [rrt_stats(n, rng) for _ in range(trials)]
    out = {k: summarize([r[k] for r in rows]) for k in rows[0]}
    out["height_over_depth_last"] = (out["height"]["mean"]
                                     / out["depth_last"]["mean"])
    births = sorted(r["argmax_birth"] for r in rows)
    out["argmax_birth_median"] = births[len(births) // 2]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(run_rrt(2000, 5, 1))); return
    res = {}
    res["rrt_n5000"] = run_rrt(5000, 300, 12101)
    res["rrt_n50000"] = run_rrt(50000, 200, 12102)
    res["rrt_n50000_seed2"] = run_rrt(50000, 100, 12112)
    rng = random.Random(12103)
    res["port_n50000_height"] = summarize(
        [port_height(50000, rng) for _ in range(200)])
    res["height_ratio_50000_5000"] = (res["rrt_n50000"]["height"]["mean"]
                                      / res["rrt_n5000"]["height"]["mean"])
    res["port_over_rrt_height"] = (res["port_n50000_height"]["mean"]
                                   / res["rrt_n50000"]["height"]["mean"])
    res["theory"] = {
        "height_n50000": math.e * math.log(50000) - 1.5 * math.log(math.log(50000)),
        "height_n5000": math.e * math.log(5000) - 1.5 * math.log(math.log(5000)),
        "depth_last_mean_n50000": sum(1.0 / i for i in range(1, 50000)),
    }
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

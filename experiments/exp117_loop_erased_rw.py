#!/usr/bin/env python3
"""Experiment 117: loop-erased random walk length scaling.

Simple RW from origin until exit of disc/sphere radius R, chronological
loop erasure via last-occurrence jumps. 2D dimension predicted 5/4
(alternatives: raw R^2, straight R); 3D dimension about 1.62.
"""
import argparse, json, math
import numpy as np


def loop_erase(path):
    """Chronological loop erasure of a list of hashable vertices.

    Last-occurrence jump: i -> last[path[i]] + 1. Consecutive kept
    vertices are adjacent because the vertex after the last occurrence
    of path[i] is a neighbour of path[i].
    """
    last = {}
    for i, v in enumerate(path):
        last[v] = i
    out = []
    i = 0
    n = len(path)
    while i < n:
        out.append(path[i])
        i = last[path[i]] + 1
    return out


def one_walk(rng, radius, dim):
    pos = np.zeros(dim, dtype=np.int64)
    chunks = [pos.copy()[None, :]]
    raw_steps = 0
    while True:
        m = 8192
        axes = rng.integers(0, dim, size=m)
        signs = rng.choice(np.array([-1, 1]), size=m)
        steps = np.zeros((m, dim), dtype=np.int64)
        steps[np.arange(m), axes] = signs
        pts = pos + np.cumsum(steps, axis=0)
        r2 = np.einsum("ij,ij->i", pts, pts)
        hit = np.nonzero(r2 >= radius * radius)[0]
        if len(hit):
            k = int(hit[0])
            chunks.append(pts[:k + 1])
            raw_steps += k + 1
            break
        chunks.append(pts)
        raw_steps += m
        pos = pts[-1]
    pts = np.vstack(chunks)
    path = [tuple(row) for row in pts.tolist()]
    erased = loop_erase(path)
    inner = None
    if dim == 2:
        half = radius / 2.0
        inner = sum(1 for x, y in erased if x * x + y * y <= half * half) / len(erased)
    return {"length": len(erased) - 1, "raw_steps": raw_steps, "inner_frac": inner}


def aggregate(radius, trials, seed, dim=2):
    rng = np.random.default_rng(seed)
    lengths = np.empty(trials); raw = np.empty(trials); inner = []
    for t in range(trials):
        r = one_walk(rng, radius, dim)
        lengths[t] = r["length"]; raw[t] = r["raw_steps"]
        if r["inner_frac"] is not None:
            inner.append(r["inner_frac"])
    out = {
        "dim": dim, "R": radius, "trials": trials, "seed": seed,
        "mean_length": float(lengths.mean()),
        "se_length": float(lengths.std(ddof=1) / math.sqrt(trials)),
        "sd_over_mean": float(lengths.std(ddof=1) / lengths.mean()),
        "median_length": float(np.median(lengths)),
        "mean_raw_over_R2": float(raw.mean() / radius ** 2),
    }
    if inner:
        out["inner_frac_mean"] = float(np.mean(inner))
        out["inner_frac_se"] = float(np.std(inner, ddof=1) / math.sqrt(len(inner)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(12, 30, seed=1))); return
    plan2d = [(12, 5000, 11701), (24, 3000, 11702), (48, 1500, 11703), (96, 600, 11704)]
    res2d = [aggregate(r, t, s, dim=2) for r, t, s in plan2d]
    alt = aggregate(48, 1500, seed=11799, dim=2)
    res3d = [aggregate(24, 2000, 11705, dim=3), aggregate(48, 800, 11706, dim=3)]
    xs = [math.log(r["R"]) for r in res2d]; ys = [math.log(r["mean_length"]) for r in res2d]
    mx = sum(xs) / len(xs); my = sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(json.dumps({
        "res2d": res2d, "alt_seed_R48": alt, "res3d": res3d,
        "ratio_96_48": res2d[3]["mean_length"] / res2d[2]["mean_length"],
        "ratio_48_24": res2d[2]["mean_length"] / res2d[1]["mean_length"],
        "loglog_slope": slope,
        "coeff_R96": res2d[3]["mean_length"] / 96 ** 1.25,
        "ratio_3d_48_24": res3d[1]["mean_length"] / res3d[0]["mean_length"],
        "alt_ratio": alt["mean_length"] / res2d[2]["mean_length"],
    }, indent=1))


if __name__ == "__main__":
    main()

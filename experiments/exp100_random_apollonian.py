#!/usr/bin/env python3
"""Experiment 100: random Apollonian triangulation.

Start from a triangle; repeatedly pick a face uniformly, insert a node
inside it and connect it to the three corners.  A node of degree d lies
in ~d faces and there are ~2N faces, so dd/dt = d/(2t): degree grows
like 3*sqrt(N/s) for a node born at time s, the tail is P(d>x) ~ 9/x^2
and the max degree is sqrt(N)-scale -- unlike deterministic Apollonian
subdivision (max ~ N^(log2/log3)) and unlike Barabasi-Albert (same tail
exponent but clustering -> 0; here c_i = (2d-3)/C(d,2) ~ 4/d).

Robustness: tetrahedron start; deterministic all-face subdivision.
"""
import argparse
import json
import math
import random


def _metrics(degrees, tris):
    n = len(degrees)
    ge = lambda x: sum(1 for d in degrees if d >= x) / n
    p10, p100 = ge(10), ge(100)
    slope = (-math.log(p100 / p10) / math.log(10.0)) if p100 > 0 else None
    clus = sum(t / (d * (d - 1) / 2) if d >= 2 else 0.0
               for d, t in zip(degrees, tris)) / n
    return {"n": n, "max_deg": max(degrees), "mean_deg": sum(degrees) / n,
            "frac_ge10": p10, "frac_ge30": ge(30), "frac_ge100": p100,
            "ccdf_slope_10_100": slope,
            "frac_deg3": sum(1 for d in degrees if d == 3) / n,
            "mean_clustering": clus}


def simulate(n_target, seed, start="triangle"):
    rng = random.Random(seed)
    if start == "triangle":
        degrees = [2, 2, 2]
        tris = [1, 1, 1]
        faces = [(0, 1, 2)]
    elif start == "tetra":
        degrees = [3, 3, 3, 3]
        tris = [3, 3, 3, 3]
        faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    else:
        raise ValueError(start)
    while len(degrees) < n_target:
        i = rng.randrange(len(faces))
        a, b, c = faces[i]
        new = len(degrees)
        degrees.append(3)
        tris.append(3)
        for v in (a, b, c):
            degrees[v] += 1
            tris[v] += 2
        faces[i] = (a, b, new)
        faces.append((b, c, new))
        faces.append((c, a, new))
    out = _metrics(degrees, tris)
    out["faces"] = len(faces)
    out["start"] = start
    return out


def deterministic(generations):
    degrees = [2, 2, 2]
    tris = [1, 1, 1]
    faces = [(0, 1, 2)]
    for _ in range(generations):
        new_faces = []
        for a, b, c in faces:
            new = len(degrees)
            degrees.append(3)
            tris.append(3)
            for v in (a, b, c):
                degrees[v] += 1
                tris[v] += 2
            new_faces += [(a, b, new), (b, c, new), (c, a, new)]
        faces = new_faces
    out = _metrics(degrees, tris)
    out["faces"] = len(faces)
    out["generations"] = generations
    return out


def aggregate(n_target, trials, seed, start="triangle"):
    rows = [simulate(n_target, seed + i, start) for i in range(trials)]
    out = {"kind": "random", "n": n_target, "trials": trials,
           "seed": seed, "start": start}
    for key in rows[0]:
        if key in ("n", "start"):
            continue
        vals = [r[key] for r in rows if r[key] is not None]
        if not vals:
            out[key] = None
            out[key + "_se"] = None
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        out[key] = mean
        out[key + "_se"] = math.sqrt(var / len(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        print(json.dumps(aggregate(500, 5, seed=1)))
        print(json.dumps(deterministic(4)))
        return
    print(json.dumps(aggregate(2000, 300, seed=20261271)), flush=True)
    print(json.dumps(aggregate(20000, 300, seed=20261272)), flush=True)
    print(json.dumps(aggregate(20000, 300, seed=20261273,
                               start="tetra")), flush=True)
    print(json.dumps(aggregate(20000, 100, seed=777101)), flush=True)
    d = deterministic(9)
    d["kind"] = "deterministic"
    print(json.dumps(d), flush=True)


if __name__ == "__main__":
    main()

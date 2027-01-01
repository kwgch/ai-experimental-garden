#!/usr/bin/env python3
"""Bottleneck timing in the Kingman coalescent (exp720, follow-up).

A population bottleneck multiplies the coalescence rate; equivalently the
genealogy is generated in effective time and event times are mapped to
real time by a piecewise-linear transform. The same genealogies are
scored under every transform (paired comparison):
  none       : identity
  recent10   : rate x10 for real t<0.01  (effective t<0.1)
  recent100  : rate x100 for real t<0.001 (effective t<0.1, same area)
  ancient10  : rate x10 for real t>1
"""
import json
import math
import random
import statistics


def map_time(t, kind):
    if kind == "none":
        return t
    if kind == "recent10":
        return t / 10.0 if t <= 0.1 else 0.01 + (t - 0.1)
    if kind == "recent100":
        return t / 100.0 if t <= 0.1 else 0.001 + (t - 0.1)
    if kind == "ancient10":
        return t if t <= 1.0 else 1.0 + (t - 1.0) / 10.0
    raise ValueError(kind)


def genealogy(n, rng):
    """Return (intervals, external merge times, tmrca) in effective time.

    intervals: list of (k, t_start, dt). External merge time of a leaf is
    when its external branch ends (branch starts at 0).
    """
    external = [True] * n
    intervals = []
    merge_times = []
    t = 0.0
    rand = rng.random
    for k in range(n, 1, -1):
        dt = -math.log(1.0 - rand()) / (k * (k - 1) / 2.0)
        intervals.append((k, t, dt))
        t += dt
        i = rng.randrange(k)
        j = rng.randrange(k - 1)
        if j >= i:
            j += 1
        for idx in (i, j):
            if external[idx]:
                merge_times.append(t)
        hi, lo = max(i, j), min(i, j)
        external[hi] = external[-1]
        external.pop()
        external[lo] = False
    return intervals, merge_times, t


def score(intervals, merge_times, tmrca, kind):
    ext_durations = [map_time(t, kind) for t in merge_times]
    total = sum(k * (map_time(t0 + dt, kind) - map_time(t0, kind))
                for k, t0, dt in intervals)
    return {
        "tmrca": map_time(tmrca, kind),
        "ext_total": sum(ext_durations),
        "max_ext": max(ext_durations),
        "total": total,
    }


def agg(values):
    m = statistics.fmean(values)
    sd = statistics.pstdev(values)
    return {
        "mean": round(m, 6),
        "median": round(statistics.median(values), 6),
        "sd": round(sd, 6),
        "se_mean": round(sd / math.sqrt(len(values)), 6),
    }


def main():
    n, reps = 1000, 10000
    rng = random.Random(720)
    kinds = ("none", "recent10", "recent100", "ancient10")
    acc = {kind: {"tmrca": [], "ext_total": [], "max_ext": [], "total": []}
           for kind in kinds}
    for _ in range(reps):
        intervals, merge_times, tmrca = genealogy(n, rng)
        for kind in kinds:
            s = score(intervals, merge_times, tmrca, kind)
            for key, val in s.items():
                acc[kind][key].append(val)
    for kind in kinds:
        out = {"kind": kind, "n": n, "reps": reps}
        for key in acc[kind]:
            out[key] = agg(acc[kind][key])
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

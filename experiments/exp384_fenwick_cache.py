#!/usr/bin/env python3
"""exp384: Fenwick vs segment tree in cache-line units (Uncertainty383).

n=8192 int64 entries; cache line = 8 entries (variant 16).
Ops: prefix query and point update. Exact enumeration of distinct lines
per op (uniform and Zipf-weighted), plus LRU cache simulation (128 lines,
variants 32/512) over random op sequences.
"""
import os
import random
import statistics
from collections import OrderedDict

N = 8192


def fen_query(n, i):  # prefix [0,i), i in 1..n, 1-based tree indices
    out = []
    while i > 0:
        out.append(i)
        i -= i & -i
    return out


def fen_update(n, i):  # point i, i in 1..n
    out = []
    while i <= n:
        out.append(i)
        i += i & -i
    return out


def seg_query(n, idx):  # prefix [0,idx), idx in 0..n-1 -> use idx+1 length
    l, r = n, n + idx + 1
    out = []
    while l < r:
        if l & 1:
            out.append(l); l += 1
        if r & 1:
            r -= 1; out.append(r)
        l //= 2; r //= 2
    return out


def seg_update(n, idx):  # point idx in 0..n-1
    i = n + idx
    out = []
    while i >= 1:
        out.append(i)
        i //= 2
    return out


PATHS = {
    "fen_q": lambda n, i: fen_query(n, i + 1),
    "fen_u": lambda n, i: fen_update(n, i + 1),
    "seg_q": seg_query,
    "seg_u": seg_update,
}


def enumerate_lines(n, per):
    print(f"[distinct lines n={n} per_line={per}]")
    results = {}
    weights = [1.0 / (i + 1) for i in range(n)]
    wsum = sum(weights)
    for name, fn in PATHS.items():
        steps = []
        lines = []
        zipf_lines = 0.0
        zipf_steps = 0.0
        for i in range(n):
            path = fn(n, i)
            nl = len({x // per for x in path})
            steps.append(len(path))
            lines.append(nl)
            zipf_lines += weights[i] * nl
            zipf_steps += weights[i] * len(path)
        results[name] = statistics.mean(lines)
        print(f"  {name}: steps mean={statistics.mean(steps):.4f} "
              f"median={statistics.median(steps)} "
              f"lines mean={statistics.mean(lines):.4f} "
              f"median={statistics.median(lines)} max={max(lines)} "
              f"zipf_steps={zipf_steps / wsum:.4f} "
              f"zipf_lines={zipf_lines / wsum:.4f}")
    fen = results["fen_q"] + results["fen_u"]
    seg = results["seg_q"] + results["seg_u"]
    print(f"  total lines fen={fen:.4f} seg={seg:.4f} ratio={fen / seg:.4f}")
    return results


def lru_sim(n, per, cache_lines, ops):
    """ops: list of (kind, idx) kind in {'q','u'}. Returns misses per op
    type for fenwick and segment tree on the same sequence."""
    out = {}
    for struct, qfn, ufn in [("fen", PATHS["fen_q"], PATHS["fen_u"]),
                             ("seg", PATHS["seg_q"], PATHS["seg_u"])]:
        cache = OrderedDict()
        misses = {"q": 0, "u": 0}
        counts = {"q": 0, "u": 0}
        for kind, idx in ops:
            path = qfn(n, idx) if kind == "q" else ufn(n, idx)
            counts[kind] += 1
            for x in path:
                line = x // per
                if line in cache:
                    cache.move_to_end(line)
                else:
                    misses[kind] += 1
                    cache[line] = 1
                    if len(cache) > cache_lines:
                        cache.popitem(last=False)
        out[struct] = {k: misses[k] / counts[k] for k in misses}
        total = out[struct]["q"] + out[struct]["u"]
        print(f"  {struct}: miss_q={out[struct]['q']:.4f} "
              f"miss_u={out[struct]['u']:.4f} total={total:.4f}")
    ratio = ((out["fen"]["q"] + out["fen"]["u"])
             / (out["seg"]["q"] + out["seg"]["u"]))
    print(f"  miss ratio fen/seg={ratio:.4f}")
    return out


def main():
    scale = float(os.environ.get("SCALE", "1"))
    enumerate_lines(N, 8)
    enumerate_lines(N, 16)
    nops = int(200000 * scale)
    rng = random.Random(384)
    for dist in ["uniform", "zipf"]:
        if dist == "uniform":
            idxs = [rng.randrange(N) for _ in range(nops)]
        else:
            weights = [1.0 / (i + 1) for i in range(N)]
            idxs = rng.choices(range(N), weights=weights, k=nops)
        ops = [("q" if rng.random() < 0.5 else "u", idx) for idx in idxs]
        for cache_lines in [128, 32, 512]:
            print(f"[LRU dist={dist} cache_lines={cache_lines} ops={nops}]")
            lru_sim(N, 8, cache_lines, ops)


if __name__ == "__main__":
    main()

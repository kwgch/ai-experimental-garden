"""exp227: greedy coloring of G(n,p) vs the chromatic scale.

First-fit in random order: colour class 1 is a greedy independent set
(candidate pool halves per pick at p=1/2, size ~ log2 m), later classes
shrink with the remaining pool, so colours ~ integral dm/log2 m
~ n/log2 n, about twice the chromatic scale n/(2 log2 n).
Alternative mechanism: if classes were maximum independent sets
(size ~ 2 log2 m), colours would be ~ n/(2 log2 n) (ratio ~1.1).
Robustness: degree-descending order, DSATUR, p=0.1 (b=1/(1-p) scale),
n=4000 finite-size ratio.
Centre check: vertex count n, class sizes (first/last), mean/median/sd
of colour count (no heavy tail expected; sd reported separately).
"""
import sys

import numpy as np


def adjacency_masks(n, p, rng):
    a = rng.random((n, n)) < p
    a = np.triu(a, 1)
    a = a | a.T
    packed = np.packbits(a, axis=1, bitorder="little")
    masks = [int.from_bytes(row.tobytes(), "little") for row in packed]
    degrees = a.sum(axis=1)
    return masks, degrees


def first_fit(masks, order):
    """Return (n_colours, class_sizes). class_adj[c] = vertices adjacent
    to some member of class c; v takes first class not adjacent to v."""
    class_adj = []
    sizes = []
    for v in order:
        v = int(v)
        bit = 1 << v
        for c in range(len(class_adj)):
            if not class_adj[c] & bit:
                class_adj[c] |= masks[v]
                sizes[c] += 1
                break
        else:
            class_adj.append(masks[v])
            sizes.append(1)
    return len(class_adj), sizes


def dsatur(masks, degrees, n):
    colour = np.full(n, -1)
    sat = np.zeros(n, dtype=int)          # saturation count
    forbidden = [0] * n                   # colour bitmask per vertex
    uncoloured = np.ones(n, dtype=bool)
    for _ in range(n):
        score = np.where(uncoloured, sat * (n + 1) + degrees, -1)
        v = int(np.argmax(score))
        f = forbidden[v]
        c = 0
        while f >> c & 1:
            c += 1
        colour[v] = c
        uncoloured[v] = False
        nbrs = masks[v]
        u = 0
        m = nbrs
        while m:
            if m & 1 and colour[u] < 0 and not (forbidden[u] >> c) & 1:
                forbidden[u] |= 1 << c
                sat[u] += 1
            m >>= 1
            u += 1
    return int(colour.max()) + 1


def run(n, p, trials, seed, dsatur_trials=0):
    rng = np.random.default_rng(seed)
    colours, first_class, last_class = [], [], []
    deg_colours, dsat_colours = [], []
    for t in range(trials):
        masks, degrees = adjacency_masks(n, p, rng)
        order = rng.permutation(n)
        k, sizes = first_fit(masks, order)
        colours.append(k)
        first_class.append(sizes[0])
        last_class.append(sizes[-1])
        k_deg, _ = first_fit(masks, np.argsort(-degrees))
        deg_colours.append(k_deg)
        if t < dsatur_trials:
            dsat_colours.append(dsatur(masks, degrees, n))
        if (t + 1) % 20 == 0:
            print(f"  n={n} p={p} trial {t + 1}/{trials} "
                  f"mean_colours={np.mean(colours):.2f}", flush=True)
    c = np.array(colours, dtype=float)
    out = dict(n=n, p=p, trials=trials, mean=c.mean(),
               se=c.std(ddof=1) / np.sqrt(trials), median=np.median(c),
               sd=c.std(ddof=1), first=np.mean(first_class),
               last=np.mean(last_class),
               deg_mean=np.mean(deg_colours),
               deg_ratio=np.mean(deg_colours) / c.mean())
    if dsat_colours:
        out["dsatur_mean"] = float(np.mean(dsat_colours))
        out["dsatur_se"] = float(np.std(dsat_colours, ddof=1)
                                 / np.sqrt(len(dsat_colours)))
    scale = n / np.log2(n) if p == 0.5 else n / (np.log(n) / np.log(1 / (1 - p)))
    out["scale_n_over_logb"] = scale
    out["ratio_to_scale"] = c.mean() / scale
    out["ratio_to_chromatic_scale"] = c.mean() / (scale / 2)
    print(out, flush=True)
    return out


if __name__ == "__main__":
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    if smoke:
        run(200, 0.5, 5, seed=1, dsatur_trials=2)
    else:
        run(1000, 0.5, 120, seed=227001, dsatur_trials=40)
        run(1000, 0.5, 40, seed=227002)          # second seed
        run(1000, 0.1, 80, seed=227003)
        run(4000, 0.5, 30, seed=227004)

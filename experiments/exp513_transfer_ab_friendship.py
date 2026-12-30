#!/usr/bin/env python3
"""exp513 transfer A x B: friendship paradox in configuration model.

A (measurement/definition, exp457) x B (summary separation / tail, exp497-498)
on an untouched substrate. Mean degree fixed at 4 across degree laws;
edge-end mean = sum D^2 / sum D (identity), per-node neighbour mean and
paradox fraction depend on pairing mode (random / assortative / disassortative)
even for the identical degree sequence.
"""
import math
import random
import statistics


def pair_neighbour_sums(degrees, mode, rng):
    """Return (neighbour_degree_sum, neighbour_count) per node via stub pairing."""
    stubs = []
    for i, d in enumerate(degrees):
        stubs.extend([i] * d)
    if len(stubs) % 2:
        stubs.append(rng.randrange(len(degrees)))
    if mode == "random":
        rng.shuffle(stubs)
        pairs = [(stubs[i], stubs[i + 1]) for i in range(0, len(stubs), 2)]
    elif mode == "assortative":
        # shuffle within equal-degree blocks, pair adjacent; odd stub carries over
        by_deg = {}
        for node in stubs:
            by_deg.setdefault(degrees[node], []).append(node)
        ordered, carry = [], []
        for d in sorted(by_deg):
            block = carry + by_deg[d]
            rng.shuffle(block)
            if len(block) % 2:
                carry = [block.pop()]
            else:
                carry = []
            ordered.extend(block)
        if carry:
            ordered.extend(carry)
        pairs = [(ordered[i], ordered[i + 1]) for i in range(0, len(ordered) - 1, 2)]
    elif mode == "disassortative":
        ordered = sorted(stubs, key=lambda node: degrees[node])
        half = len(ordered) // 2
        pairs = [(ordered[i], ordered[half + i]) for i in range(half)]
    else:
        raise ValueError(mode)
    nsum = [0] * len(degrees)
    ncnt = [0] * len(degrees)
    for a, b in pairs:
        if a == b:
            continue
        nsum[a] += degrees[b]
        ncnt[a] += 1
        nsum[b] += degrees[a]
        ncnt[b] += 1
    return nsum, ncnt


def metrics(degrees, nsum, ncnt):
    total = sum(degrees)
    edge_end = sum(d * d for d in degrees) / total
    # median edge-end degree: degree at cumulative stub share 0.5
    med_edge = None
    counts = {}
    for d in degrees:
        counts[d] = counts.get(d, 0) + 1
    cum = 0
    for d in sorted(counts):
        cum += d * counts[d]
        if cum >= total / 2:
            med_edge = d
            break
    avgs = [nsum[i] / ncnt[i] for i in range(len(degrees)) if ncnt[i] > 0]
    frac = statistics.mean(
        1.0 if nsum[i] / ncnt[i] > degrees[i] else 0.0
        for i in range(len(degrees)) if ncnt[i] > 0
    )
    return {
        "mean_deg": total / len(degrees),
        "edge_end": edge_end,
        "med_deg": statistics.median(degrees),
        "med_edge": med_edge,
        "per_node_neigh": statistics.mean(avgs),
        "frac_paradox": frac,
        "max_deg": max(degrees),
    }


def gen_degrees(kind, n, rng):
    if kind == "regular4":
        return [4] * n
    if kind == "mixture":
        degs = [2] * int(0.9 * n) + [22] * (n - int(0.9 * n))
        rng.shuffle(degs)
        return degs
    if kind == "poisson4":
        out = []
        limit = math.exp(-4.0)
        for _ in range(n):
            k, p = 0, 1.0
            while True:
                p *= rng.random()
                if p <= limit:
                    break
                k += 1
            out.append(k)
        return out
    if kind == "geometric":
        return [int(math.log(1 - rng.random()) / math.log(0.75)) + 1 for _ in range(n)]
    raise ValueError(kind)


def main():
    n, reps = 10000, 16
    for kind in ("regular4", "poisson4", "geometric", "mixture"):
        for mode in ("random", "assortative", "disassortative"):
            rows = []
            for rep in range(reps):
                rng = random.Random(hash((kind, mode, rep)) & 0xFFFFFFFF)
                degs = gen_degrees(kind, n, rng)
                if sum(degs) % 2:
                    degs[rng.randrange(n)] += 1
                nsum, ncnt = pair_neighbour_sums(degs, mode, rng)
                rows.append(metrics(degs, nsum, ncnt))
            def ms(key):
                vals = [r[key] for r in rows]
                return f"{statistics.mean(vals):.3f}±{statistics.pstdev(vals)/math.sqrt(reps):.3f}"
            print(f"{kind:10s} {mode:15s} mean_deg={ms('mean_deg')} edge_end={ms('edge_end')} "
                  f"med_deg={ms('med_deg')} med_edge={ms('med_edge')} "
                  f"per_node_neigh={ms('per_node_neigh')} frac_paradox={ms('frac_paradox')} "
                  f"max_deg={ms('max_deg')}", flush=True)


if __name__ == "__main__":
    main()

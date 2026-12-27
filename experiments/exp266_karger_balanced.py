"""exp266: Karger success on balanced sparse mincuts (Uncertainty265).

Random edge permutation = Karger contraction order. Contract in
permutation order until 2 components; final cut = crossing edges.
Centre check: n, edge count, mincut value; success is binary mean
with SE, final cut mean/median separated.
"""
import random
import statistics
import sys


def cycle_edges(offset, size):
    return [(offset + i, offset + (i + 1) % size) for i in range(size)]


def circulant_edges(offset, size, jumps):
    edges = []
    for j in jumps:
        if j * 2 == size:
            for i in range(size // 2):
                edges.append((offset + i, offset + i + j))
        else:
            for i in range(size):
                edges.append((offset + i, offset + (i + j) % size))
    return edges


def two_cycles(size, bridges):
    edges = cycle_edges(0, size) + cycle_edges(size, size)
    for k in range(bridges):
        edges.append((k * (size // max(bridges, 1)), size + k * (size // max(bridges, 1))))
    return 2 * size, edges


def two_circulant(size, jumps, bridges):
    edges = circulant_edges(0, size, jumps) + circulant_edges(size, size, jumps)
    for k in range(bridges):
        edges.append((k * 17 % size, size + (k * 17 % size)))
    return 2 * size, edges


def two_grids(rows, cols, bridges):
    # two rows x cols grids side by side, bridges between facing columns
    def idx(side, r, c):
        return side * rows * cols + r * cols + c
    edges = []
    for side in (0, 1):
        for r in range(rows):
            for c in range(cols):
                if r + 1 < rows:
                    edges.append((idx(side, r, c), idx(side, r + 1, c)))
                if c + 1 < cols:
                    edges.append((idx(side, r, c), idx(side, r, c + 1)))
    for k in range(bridges):
        r = k % rows
        edges.append((idx(0, r, cols - 1), idx(1, r, 0)))
    return 2 * rows * cols, edges


def random_regular(n, d, rng):
    # configuration model with rejection of loops/multiedges (retry whole)
    while True:
        stubs = [v for v in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        edges = []
        seen = set()
        ok = True
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b:
                ok = False
                break
            key = (min(a, b), max(a, b))
            if key in seen:
                ok = False
                break
            seen.add(key)
            edges.append((a, b))
        if ok:
            return n, edges


def karger_cut(n, edges, rng):
    order = list(range(len(edges)))
    rng.shuffle(order)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for ei in order:
        if comps <= 2:
            break
        a, b = edges[ei]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            comps -= 1
    cut = 0
    sizes = {}
    for v in range(n):
        r = find(v)
        sizes[r] = sizes.get(r, 0) + 1
    for a, b in edges:
        if find(a) != find(b):
            cut += 1
    small = min(sizes.values()) if sizes else 0
    return cut, small


def run_condition(name, n, edges, mincut, trials, rng):
    cuts = []
    smalls = []
    for _ in range(trials):
        cut, small = karger_cut(n, edges, rng)
        cuts.append(cut)
        smalls.append(small)
    succ = sum(1 for c in cuts if c == mincut) / trials
    se = (succ * (1 - succ) / trials) ** 0.5
    print(f"{name}: n={n} E={len(edges)} mincut={mincut} trials={trials} "
          f"success={succ:.4f}(SE{se:.4f}) cut_mean={statistics.fmean(cuts):.3f} "
          f"cut_median={statistics.median(cuts)} small_median={statistics.median(smalls)}")
    return succ


def run(trials=20000, seed=266001):
    rng = random.Random(seed)
    n, e = two_cycles(50, 1)
    run_condition("two_C50_bridge1", n, e, 1, trials, rng)
    n, e = two_cycles(100, 1)
    run_condition("two_C100_bridge1", n, e, 1, trials, rng)
    n, e = two_circulant(50, [1, 2], 2)
    run_condition("two_circ_deg4_bridge2", n, e, 2, trials, rng)
    n, e = two_circulant(50, [1, 25], 2)
    run_condition("two_circ_deg3_bridge2", n, e, 2, trials, rng)
    # random 3-regular: fresh graph every 200 trials to average over graphs
    cuts = []
    for g in range(trials // 200):
        n, e = random_regular(100, 3, rng)
        for _ in range(200):
            cut, _ = karger_cut(n, e, rng)
            cuts.append(cut)
    succ = sum(1 for c in cuts if c == 3) / len(cuts)
    se = (succ * (1 - succ) / len(cuts)) ** 0.5
    print(f"random_3regular_n100: n=100 E=150 mincut=3 trials={len(cuts)} "
          f"success={succ:.4f}(SE{se:.4f}) cut_mean={statistics.fmean(cuts):.3f} "
          f"cut_median={statistics.median(cuts)}")
    n, e = two_grids(5, 10, 3)
    run_condition("two_grid5x10_bridge3", n, e, 2, trials, rng)
    n, e = two_cycles(50, 2)
    run_condition("two_C50_bridge2_ref", n, e, 2, trials, rng)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run(trials=400)
    elif len(sys.argv) > 1 and sys.argv[1] == "altseed":
        rng = random.Random(999266)
        n, e = two_cycles(50, 1)
        run_condition("altseed_two_C50_bridge1", n, e, 1, 20000, rng)
    else:
        run()

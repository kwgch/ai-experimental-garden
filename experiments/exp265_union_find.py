"""exp265: union-find depth under random pair unions.

n=131072, m random pair unions (Erdos-Renyi c=2m/n). Compare
union-by-rank / by-size / naive linking, no path compression during
build, then a full find sweep with compression.
Centre check: n, m, component count; depth mean/median/max separated
(depth is bounded, mean is safe; median reported anyway).
"""
import random
import statistics
import sys


def build(n, pairs, mode):
    parent = list(range(n))
    rank = [0] * n
    size = [1] * n

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        if mode == "naive":
            parent[ri] = rj
        elif mode == "rank":
            if rank[ri] < rank[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            if rank[ri] == rank[rj]:
                rank[ri] += 1
        elif mode == "size":
            if size[ri] < size[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            size[ri] += size[rj]
        else:
            raise ValueError(mode)
    return parent


def build_naive_fast(n, pairs):
    """Identical naive tree to build(mode='naive'), but component roots
    are tracked with an auxiliary compressed DSU so deep chains do not
    make each find O(depth)."""
    parent = list(range(n))
    aux = list(range(n))
    size = [1] * n
    naive_root = list(range(n))  # indexed by aux root

    def find(x):
        while aux[x] != x:
            aux[x] = aux[aux[x]]
            x = aux[x]
        return x

    for i, j in pairs:
        ai, aj = find(i), find(j)
        if ai == aj:
            continue
        new_root = naive_root[aj]
        parent[naive_root[ai]] = new_root
        if size[ai] < size[aj]:
            ai, aj = aj, ai
        aux[aj] = ai
        size[ai] += size[aj]
        naive_root[ai] = new_root
    return parent


def depths(parent):
    n = len(parent)
    dep = [-1] * n
    for x in range(n):
        if dep[x] >= 0:
            continue
        stack = []
        y = x
        while dep[y] < 0 and parent[y] != y:
            stack.append(y)
            y = parent[y]
        if dep[y] < 0:
            dep[y] = 0
        d = dep[y]
        for node in reversed(stack):
            d += 1
            dep[node] = d
    return dep


def compress_sweep(parent, order):
    parent = parent[:]
    for x in order:
        root = x
        while parent[root] != root:
            root = parent[root]
        y = x
        while parent[y] != root:
            parent[y], y = root, parent[y]
    return parent


def trial(n, m, rng):
    pairs = []
    for _ in range(m):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        pairs.append((i, j))
    out = {}
    for mode in ("rank", "size", "naive"):
        parent = build_naive_fast(n, pairs) if mode == "naive" else build(n, pairs, mode)
        dep = depths(parent)
        comps = sum(1 for x in range(n) if parent[x] == x)
        out[mode] = {
            "comp_frac": comps / n,
            "mean_depth": statistics.fmean(dep),
            "median_depth": statistics.median(dep),
            "max_depth": max(dep),
        }
        if mode == "rank":
            order = list(range(n))
            rng.shuffle(order)
            dep2 = depths(compress_sweep(parent, order))
            out["rank_compressed"] = {
                "mean_depth": statistics.fmean(dep2),
                "max_depth": max(dep2),
            }
    return out


def summarise(rows, key, field):
    vals = [r[key][field] for r in rows]
    mean = statistics.fmean(vals)
    se = statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    return mean, se, statistics.median(vals)


def run(n=131072, trials=30, seed=265001):
    for m_frac in (0.5, 1.0, 2.0):
        rng = random.Random(seed + int(m_frac * 10))
        rows = [trial(n, int(m_frac * n), rng) for _ in range(trials)]
        print(f"m/n={m_frac} n={n} trials={trials}")
        for mode in ("rank", "size", "naive"):
            cf, cfse, _ = summarise(rows, mode, "comp_frac")
            md, mdse, _ = summarise(rows, mode, "mean_depth")
            med, _, _ = summarise(rows, mode, "median_depth")
            mx, _, _ = summarise(rows, mode, "max_depth")
            print(f"  {mode}: comp_frac={cf:.4f}(SE{cfse:.4f}) "
                  f"mean_depth={md:.4f}(SE{mdse:.4f}) median_depth_mean={med} "
                  f"max_depth_mean={mx:.2f} max_depth_max={max(r[mode]['max_depth'] for r in rows)}")
        cm, cmse, _ = summarise(rows, "rank_compressed", "mean_depth")
        print(f"  rank_compressed: mean_depth={cm:.4f}(SE{cmse:.4f}) "
              f"max_depth_max={max(r['rank_compressed']['max_depth'] for r in rows)}")
        if m_frac == 1.0:
            ratios = [r["naive"]["mean_depth"] / r["rank"]["mean_depth"] for r in rows]
            sratios = [r["size"]["mean_depth"] / r["rank"]["mean_depth"] for r in rows]
            print(f"  naive/rank mean_depth ratio mean={statistics.fmean(ratios):.3f} "
                  f"median={statistics.median(ratios):.3f}")
            print(f"  size/rank mean_depth ratio mean={statistics.fmean(sratios):.3f} "
                  f"median={statistics.median(sratios):.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run(n=8192, trials=3)
    elif len(sys.argv) > 1 and sys.argv[1] == "altseed":
        rng = random.Random(999265)
        rows = [trial(131072, 131072, rng) for _ in range(30)]
        md, mdse, _ = summarise(rows, "rank", "mean_depth")
        cf, cfse, _ = summarise(rows, "rank", "comp_frac")
        print(f"altseed m=n: comp_frac={cf:.4f}(SE{cfse:.4f}) mean_depth={md:.4f}(SE{mdse:.4f})")
    else:
        run()

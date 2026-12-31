"""exp661: self-avoiding walk end-to-end scaling via pivot algorithm.

2D nu=3/4 (slope 1.5), 3D nu~0.588 (slope 1.176), plain RW slope 1.
"""
import itertools
import math
import random
import statistics


def transforms(dim):
    """All signed permutation matrices as (perm, signs) tuples."""
    out = []
    for perm in itertools.permutations(range(dim)):
        for signs in itertools.product((1, -1), repeat=dim):
            if perm == tuple(range(dim)) and signs == (1,) * dim:
                continue  # identity excluded
            out.append((perm, signs))
    return out


def apply_tf(tf, v):
    perm, signs = tf
    return tuple(signs[i] * v[perm[i]] for i in range(len(v)))


def count_saw(n, dim=2):
    """Exact enumeration of SAWs of n steps (small n only)."""
    dirs = []
    for i in range(dim):
        for s in (1, -1):
            d = [0] * dim
            d[i] = s
            dirs.append(tuple(d))
    start = (0,) * dim
    total = 0
    stack = [(start, frozenset([start]), 0)]
    while stack:
        pos, seen, depth = stack.pop()
        if depth == n:
            total += 1
            continue
        for d in dirs:
            nxt = tuple(pos[i] + d[i] for i in range(dim))
            if nxt not in seen:
                stack.append((nxt, seen | {nxt}, depth + 1))
    return total


def pivot_sample(n, dim, samples, spacing, burn, rng, want_contacts=False):
    """Pivot-algorithm SAW sampler. Returns dict of sample lists + acceptance."""
    tfs = transforms(dim)
    walk = [tuple([i] + [0] * (dim - 1)) for i in range(n + 1)]
    occ = set(walk)
    re2, rg2, contacts = [], [], []
    attempts = accepted = 0
    total_attempts = burn + samples * spacing
    for step in range(total_attempts):
        k = rng.randrange(1, n)
        tf = tfs[rng.randrange(len(tfs))]
        pivot = walk[k]
        head = set(walk[:k])  # pivot itself excluded; tail may revisit pivot only at k
        new_tail = []
        ok = True
        for p in walk[k + 1:]:
            rel = tuple(p[i] - pivot[i] for i in range(dim))
            q = apply_tf(tf, rel)
            np_ = tuple(pivot[i] + q[i] for i in range(dim))
            if np_ in head:
                ok = False
                break
            new_tail.append(np_)
        attempts += 1
        if ok:
            accepted += 1
            walk = walk[:k + 1] + new_tail
            occ = set(walk)
        if step >= burn and (step - burn) % spacing == spacing - 1:
            end = walk[-1]
            re2.append(sum(c * c for c in end))
            cen = [sum(p[i] for p in walk) / (n + 1) for i in range(dim)]
            rg2.append(sum(sum((p[i] - cen[i]) ** 2 for i in range(dim))
                           for p in walk) / (n + 1))
            if want_contacts:
                pos_index = {p: i for i, p in enumerate(walk)}
                c = 0
                for i, p in enumerate(walk):
                    for ax in range(dim):
                        q = list(p)
                        q[ax] += 1
                        j = pos_index.get(tuple(q))
                        if j is not None and abs(j - i) > 1:
                            c += 1
                contacts.append(c)
    return {"re2": re2, "rg2": rg2, "contacts": contacts,
            "acceptance": accepted / attempts, "attempts": attempts}


def rw_re2_samples(n, reps, rng):
    """2D plain RW squared end-to-end via bit tricks."""
    out = []
    mask = (1 << n) - 1
    for _ in range(reps):
        axis = rng.getrandbits(n) & mask   # 1 = x step
        sign = rng.getrandbits(n) & mask   # 1 = +
        x = 2 * (axis & sign).bit_count() - axis.bit_count()
        ybits = (~axis) & mask
        y = 2 * (ybits & sign).bit_count() - ybits.bit_count()
        out.append(x * x + y * y)
    return out


def slope(ns, vals):
    xs = [math.log(n) for n in ns]
    ys = [math.log(v) for v in vals]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    return (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            / sum((x - mx) ** 2 for x in xs))


def batch_se(vals, batches=10):
    m = len(vals) // batches
    means = [statistics.mean(vals[i * m:(i + 1) * m]) for i in range(batches)]
    return statistics.stdev(means) / math.sqrt(batches)


def main():
    rng = random.Random(661)
    ns = [32, 64, 128, 256, 512]
    for dim in (2, 3):
        means = []
        for n in ns:
            r = pivot_sample(n, dim, samples=3000, spacing=10, burn=4000, rng=rng)
            mu = statistics.mean(r["re2"])
            means.append(mu)
            med_re = statistics.median([math.sqrt(v) for v in r["re2"]])
            print(f"SAW dim{dim} n={n} meanRe2={mu:.2f} batchSE={batch_se(r['re2']):.2f} "
                  f"medianRe={med_re:.2f} medRe/sqrt(meanRe2)={med_re/math.sqrt(mu):.4f} "
                  f"accept={r['acceptance']:.4f}", flush=True)
        print(f"SAW dim{dim} slope={slope(ns, means):.4f} "
              f"ratio512/32={means[-1]/means[0]:.2f}", flush=True)
    means = []
    for n in ns:
        vals = rw_re2_samples(n, 20000, rng)
        means.append(statistics.mean(vals))
        print(f"RW n={n} meanRe2={means[-1]:.2f} (exact {n})", flush=True)
    print(f"RW slope={slope(ns, means):.4f}", flush=True)


if __name__ == "__main__":
    main()

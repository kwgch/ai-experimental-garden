"""exp285: consistent hashing load imbalance vs virtual nodes, remapping,
HRW alternative, Zipf popularity robustness."""
import bisect
import math
import random
import statistics
import sys


def ring_shares(rng, n, v):
    """Place v vnodes per node uniformly on circle; return node arc shares."""
    pts = sorted((rng.random(), i % n) for i in range(n * v))
    shares = [0.0] * n
    m = len(pts)
    for k in range(m):
        arc = (pts[(k + 1) % m][0] - pts[k][0]) % 1.0
        shares[pts[k][1]] += arc
    return shares


def cv_max(shares):
    mean = statistics.mean(shares)
    sd = statistics.pstdev(shares)
    return sd / mean, max(shares) / mean


def beta_cv(n, v):
    return math.sqrt((n * v - v) / (v * (n * v + 1)))


def remap_fraction(rng, n, v, keys):
    """Fraction of keys moving when node n (the n+1-th) is added to ring."""
    pts = sorted((rng.random(), i % n) for i in range(n * v))
    pos = [p for p, _ in pts]
    owners = [o for _, o in pts]
    new_pts = sorted(rng.random() for _ in range(v))
    moved = 0
    for key in keys:
        # owner before: first vnode clockwise from key
        idx = bisect.bisect_left(pos, key) % len(pos)
        # distance clockwise to that vnode vs to nearest new vnode
        d_old = (pos[idx] - key) % 1.0
        j = bisect.bisect_left(new_pts, key) % v
        d_new = (new_pts[j] - key) % 1.0
        if d_new < d_old:
            moved += 1
    return moved / len(keys)


def hrw_counts(rng, n, k):
    counts = [0] * n
    for _ in range(k):
        best, best_i = -1.0, 0
        for i in range(n):
            s = rng.random()
            if s > best:
                best, best_i = s, i
        counts[best_i] += 1
    return counts


def zipf_loads(rng, n, v, k, alpha=1.0):
    """k distinct keys with Zipf popularity hashed onto ring; node loads."""
    pts = sorted((rng.random(), i % n) for i in range(n * v))
    pos = [p for p, _ in pts]
    owners = [o for _, o in pts]
    weights = [1.0 / (i + 1) ** alpha for i in range(k)]
    total = sum(weights)
    loads = [0.0] * n
    for w in weights:
        key = rng.random()
        idx = bisect.bisect_left(pos, key) % len(pos)
        loads[owners[idx]] += w / total
    return loads


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 285
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    rng = random.Random(seed)
    n = 100
    for v, reps in [(1, 2000), (10, 2000), (100, 2000), (1000, 200)]:
        reps = max(10, int(reps * scale))
        cvs, maxs = [], []
        for _ in range(reps):
            cv, mx = cv_max(ring_shares(rng, n, v))
            cvs.append(cv)
            maxs.append(mx)
        print(f"ring v={v} reps={reps} CV={statistics.mean(cvs):.4f} "
              f"(sd {statistics.pstdev(cvs):.4f}, beta_cv {beta_cv(n, v):.4f}) "
              f"max/mean={statistics.mean(maxs):.4f} "
              f"(median {statistics.median(maxs):.4f})", flush=True)
    # remapping
    keys = [rng.random() for _ in range(int(200000 * scale) or 1000)]
    fracs = [remap_fraction(rng, n, 100, keys[:20000]) for _ in range(20)]
    print(f"remap ring 100->101 v=100 moved={statistics.mean(fracs):.4f} "
          f"(sd {statistics.pstdev(fracs):.4f})", flush=True)
    moved_mod = sum(1 for i in range(len(keys)) if i % 100 != i % 101) / len(keys)
    # keys as integers hashed uniformly: use random ints
    ints = [rng.randrange(10**9) for _ in range(len(keys))]
    moved_mod = sum(1 for i in ints if i % 100 != i % 101) / len(ints)
    print(f"remap modulo 100->101 moved={moved_mod:.4f}", flush=True)
    # HRW alternative (fewer keys at smoke scale; n*k random draws)
    k = int(100000 * scale) or 1000
    counts = hrw_counts(rng, n, k)
    cv, mx = cv_max([c / k for c in counts])
    print(f"hrw n={n} K={k} CV={cv:.4f} max/mean={mx:.4f}", flush=True)
    # Zipf robustness
    for trial in range(5):
        loads = zipf_loads(rng, n, 100, int(100000 * scale) or 1000)
        cv, mx = cv_max(loads)
        print(f"zipf trial{trial} CV={cv:.4f} max/mean={mx:.4f} "
              f"median_load/mean={statistics.median(loads) * n:.4f}", flush=True)


if __name__ == "__main__":
    main()

"""exp369: B-tree leaf occupancy vs insertion order.
Leaf capacity M keys; insert into full leaf (M+1 keys) splits  floor((M+1)/2)
+ rest (M=32 -> 16+17). Internal nodes ignored (they do not affect leaf
occupancy). Occupancy = n / (leaves*M) (capacity-weighted mean; all leaves
same M so leaf-mean identical). Median leaf occupancy also reported.
Theory: random insertion occupancy -> ln2=0.693; ascending retains 16/32,
descending retains 17/32 (split asymmetry). Alternative: bulk pack ~1.0.
Robustness: M=8 and M=128.
"""
import bisect, math, random, statistics, sys

def simulate(order, M):
    leaves = [[]]          # sorted key lists
    firsts = [None]        # first key of each leaf (None for leaf0 sentinel)
    splits = 0
    for k in order:
        # leaf index: last leaf whose first key <= k
        i = bisect.bisect_right(firsts, k, lo=1) - 1 if len(leaves) > 1 else 0
        # bisect_right with None sentinel: firsts[1:] are ints; lo=1 skips None
        leaf = leaves[i]
        bisect.insort(leaf, k)
        if i == 0:
            firsts[0] = leaf[0]
        elif k < firsts[i]:
            firsts[i] = k
        if len(leaf) > M:
            mid = (M + 1) // 2
            left, right = leaf[:mid], leaf[mid:]
            leaves[i] = left
            leaves.insert(i + 1, right)
            firsts[i] = left[0]
            firsts.insert(i + 1, right[0])
            splits += 1
    n = len(order)
    occs = [len(l) / M for l in leaves]
    return dict(n=n, leaves=len(leaves), splits=splits,
                occ=n / (len(leaves) * M),
                median=statistics.median(occs),
                q10=sorted(occs)[int(0.10 * len(occs))],
                q90=sorted(occs)[min(len(occs) - 1, int(0.90 * len(occs)))],
                min_occ=min(occs), max_occ=max(occs),
                all_keys=sorted(k for l in leaves for k in l))

def bit_reversal_order(n):
    bits = max(1, math.ceil(math.log2(n)))
    def rev(x):
        r = 0
        for _ in range(bits):
            r = (r << 1) | (x & 1); x >>= 1
        return r
    return sorted(range(n), key=rev)

def orders(n, rng):
    keys = list(range(n))
    rand = keys[:]; rng.shuffle(rand)
    blocks = [keys[i:i + 1024] for i in range(0, n, 1024)]
    rng.shuffle(blocks)
    block = [k for b in blocks for k in b]
    noisy = sorted(keys, key=lambda k: k + rng.gauss(0, 2000))
    return dict(random=rand, ascending=keys[:], descending=keys[::-1],
                block1024=block, noisy2000=noisy,
                bitrev=bit_reversal_order(n))

def main(scale=1.0):
    n = int(60000 * scale) if scale < 1 else 60000
    reps = max(3, int(10 * scale))
    print(f"n={n} reps={reps} M=32 split=16+17 ln2={math.log(2):.4f}", flush=True)
    agg = {}
    for r in range(reps):
        rng = random.Random(369000 + r)
        for name, order in orders(n, rng).items():
            res = simulate(order, 32)
            agg.setdefault(name, []).append(res)
    for name, rs in agg.items():
        occs = [r['occ'] for r in rs]
        print(f"{name}: occ_mean={statistics.mean(occs):.4f} "
              f"seed_sd={statistics.pstdev(occs):.4f} "
              f"median_leaf={statistics.mean([r['median'] for r in rs]):.4f} "
              f"leaves={statistics.mean([r['leaves'] for r in rs]):.1f} "
              f"splits={statistics.mean([r['splits'] for r in rs]):.1f} "
              f"q10={statistics.mean([r['q10'] for r in rs]):.3f} "
              f"q90={statistics.mean([r['q90'] for r in rs]):.3f} "
              f"min={min(r['min_occ'] for r in rs):.3f}", flush=True)
    # alternative mechanism: bulk pack
    leaves = math.ceil(n / 32)
    print(f"bulk_pack: occ={n/(leaves*32):.4f} leaves={leaves}", flush=True)
    # robustness M sweep, random + ascending
    for M in (8, 128):
        occs, ascs = [], []
        for r in range(reps):
            rng = random.Random(369500 + r)
            order = list(range(n)); rng.shuffle(order)
            occs.append(simulate(order, M)['occ'])
            ascs.append(simulate(list(range(n)), M)['occ'])
        print(f"robust M={M}: random_occ={statistics.mean(occs):.4f} "
              f"seed_sd={statistics.pstdev(occs):.4f} "
              f"ascending_occ={statistics.mean(ascs):.4f} "
              f"split={(M+1)//2}+{M+1-(M+1)//2}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

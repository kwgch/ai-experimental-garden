"""exp327: splay tree adaptation vs static balanced / weighted static /
treap / move-to-front list, under Zipf, uniform, sequential, repeat
locality, and permuted popularity. Cost = comparisons (depth+1).
Alternative mechanism: adaptation in general (MTF) explains the gains,
not splay specifically -- tested by MTF analytic/simulated costs.
"""
import math, random, statistics, sys
from bisect import bisect

class Splay:
    def __init__(self, n):
        self.n = n
        self.left = [-1]*n; self.right = [-1]*n; self.parent = [-1]*n
        self.root = self._build(0, n-1, -1)
    def _build(self, lo, hi, par):
        if lo > hi: return -1
        mid = (lo+hi)//2
        self.parent[mid] = par
        self.left[mid] = self._build(lo, mid-1, mid)
        self.right[mid] = self._build(mid+1, hi, mid)
        return mid
    def _rotate(self, x):
        p = self.parent[x]; g = self.parent[p]
        if self.left[p] == x:
            self.left[p] = self.right[x]
            if self.right[x] != -1: self.parent[self.right[x]] = p
            self.right[x] = p
        else:
            self.right[p] = self.left[x]
            if self.left[x] != -1: self.parent[self.left[x]] = p
            self.left[x] = p
        self.parent[p] = x; self.parent[x] = g
        if g != -1:
            if self.left[g] == p: self.left[g] = x
            else: self.right[g] = x
        else:
            self.root = x
    def access(self, key):
        x = self.root; cost = 1
        while x != key:
            x = self.left[x] if key < x else self.right[x]
            cost += 1
        while self.parent[x] != -1:
            p = self.parent[x]; g = self.parent[p]
            if g == -1:
                self._rotate(x)
            elif (self.left[g] == p) == (self.left[p] == x):
                self._rotate(p); self._rotate(x)
            else:
                self._rotate(x); self._rotate(x)
        return cost
    def inorder(self):
        out = []; stack = []; x = self.root
        while stack or x != -1:
            while x != -1:
                stack.append(x); x = self.left[x]
            x = stack.pop(); out.append(x); x = self.right[x]
        return out

def balanced_depths(n):
    depth = [0]*n
    def rec(lo, hi, d):
        if lo > hi: return
        mid = (lo+hi)//2; depth[mid] = d
        rec(lo, mid-1, d+1); rec(mid+1, hi, d+1)
    rec(0, n-1, 0)
    return depth

def weighted_depths(weights):
    """Weight-balanced (weighted-median split) static BST depths."""
    n = len(weights); depth = [0]*n
    prefix = [0.0]
    for w in weights: prefix.append(prefix[-1]+w)
    def rec(lo, hi, d):
        if lo > hi: return
        if lo == hi:
            depth[lo] = d; return
        total = prefix[hi+1]-prefix[lo]
        # smallest mid with cumulative >= half
        target = prefix[lo] + total/2
        mid = bisect(prefix, target, lo+1, hi+1) - 1
        mid = max(lo, min(hi, mid))
        depth[mid] = d
        rec(lo, mid-1, d+1); rec(mid+1, hi, d+1)
    rec(0, n-1, 0)
    return depth

def treap_depths(n, rng):
    prio = [rng.random() for _ in range(n)]
    left = [-1]*n; right = [-1]*n; parent = [-1]*n; root = -1
    # insert keys in order with heap priority (standard treap insert)
    for key in range(n):
        x = root; par = -1
        while x != -1:
            par = x
            x = left[x] if key < x else right[x]
        parent[key] = par
        if par == -1: root = key
        elif key < par: left[par] = key
        else: right[par] = key
        # bubble up
        x = key
        while parent[x] != -1 and prio[x] < prio[parent[x]]:
            p = parent[x]; g = parent[p]
            if left[p] == x:
                left[p] = right[x]
                if right[x] != -1: parent[right[x]] = p
                right[x] = p
            else:
                right[p] = left[x]
                if left[x] != -1: parent[left[x]] = p
                left[x] = p
            parent[p] = x; parent[x] = g
            if g != -1:
                if left[g] == p: left[g] = x
                else: right[g] = x
            else:
                root = x
    depth = [0]*n; stack = [(root, 0)]
    while stack:
        x, d = stack.pop(); depth[x] = d
        if left[x] != -1: stack.append((left[x], d+1))
        if right[x] != -1: stack.append((right[x], d+1))
    return depth

def mtf_expected(probs):
    """Exact iid move-to-front expected position (1-indexed)."""
    total = 1.0
    n = len(probs)
    for i in range(n):
        pi = probs[i]
        for j in range(i+1, n):
            total += 2*pi*probs[j]/(pi+probs[j])
    return total

def zipf_probs(n, alpha, perm=None):
    w = [1.0/(k+1)**alpha for k in range(n)]
    s = sum(w); p = [x/s for x in w]
    if perm is not None:
        out = [0.0]*n
        for rank, key in enumerate(perm):
            out[key] = p[rank]
        return out
    return p

def sample_keys(probs, m, rng):
    cdf = []
    acc = 0.0
    for p in probs:
        acc += p; cdf.append(acc)
    cdf[-1] = 1.0
    return [bisect(cdf, rng.random()) for _ in range(m)]

def splay_run(n, keys, warmup=0):
    sp = Splay(n)
    costs = [sp.access(k) for k in keys]
    body = costs[warmup:]
    return statistics.mean(body), statistics.median(body)

def weighted_cost(depths, probs):
    return sum(p*(d+1) for p, d in zip(probs, depths))

def main(scale=1.0):
    n = 4096; m = int(100000*scale)
    rng = random.Random(3270)
    bd = balanced_depths(n)
    print(f"scale={scale} n={n} m={m} balanced_avg_comp={statistics.mean(d+1 for d in bd):.4f} "
          f"balanced_max={max(bd)+1}")
    for alpha in (0.0, 1.0, 2.0):
        probs = zipf_probs(n, alpha)
        wd = weighted_depths(probs)
        keys = sample_keys(probs, m, rng)
        smean, smed = splay_run(n, keys, warmup=m//10)
        # second seed for headline alpha=1
        extra = ""
        if alpha == 1.0:
            keys2 = sample_keys(probs, m, random.Random(999))
            s2, _ = splay_run(n, keys2, warmup=m//10)
            extra = f" splay_seed2={s2:.4f}"
        treap_avg = statistics.mean(
            weighted_cost(treap_depths(n, random.Random(100+t)), probs)
            for t in range(8))
        mtf = mtf_expected(probs) if alpha > 0 else (n+1)/2
        ent = -sum(p*math.log2(p) for p in probs if p > 0)
        print(f"zipf alpha={alpha}: entropy_bits={ent:.3f} splay={smean:.4f} "
              f"splay_median={smed} balanced_w={weighted_cost(bd, probs):.4f} "
              f"weighted_static={weighted_cost(wd, probs):.4f} "
              f"treap_w={treap_avg:.4f} mtf_exact={mtf:.4f}{extra}")
    # permuted popularity, alpha=1
    perm = list(range(n)); random.Random(42).shuffle(perm)
    probs_p = zipf_probs(n, 1.0, perm=perm)
    keys = sample_keys(probs_p, m, rng)
    smean, smed = splay_run(n, keys, warmup=m//10)
    wd_correct = weighted_depths(probs_p)
    wd_wrong = weighted_depths(zipf_probs(n, 1.0))
    print(f"zipf1 permuted: splay={smean:.4f} median={smed} "
          f"weighted_correct={weighted_cost(wd_correct, probs_p):.4f} "
          f"weighted_misspecified={weighted_cost(wd_wrong, probs_p):.4f} "
          f"balanced_w={weighted_cost(bd, probs_p):.4f}")
    # repeat locality
    q = 0.9
    keys = []; cur = rng.randrange(n)
    for _ in range(m):
        if rng.random() >= q: cur = rng.randrange(n)
        keys.append(cur)
    smean, smed = splay_run(n, keys, warmup=m//10)
    print(f"repeat q={q}: splay={smean:.4f} median={smed} balanced_w={statistics.mean(d+1 for d in bd):.4f}")
    # sequential scans, n sweep; MTF simulated exactly on list for n=4096 first two scans
    for nn in (256, 1024, 4096, 16384):
        scans = max(2, int(200000*scale)//nn)
        keys = list(range(nn))*scans
        smean, smed = splay_run(nn, keys, warmup=nn)  # drop first scan
        bdn = balanced_depths(nn)
        treap_avg = statistics.mean(
            statistics.mean(d+1 for d in treap_depths(nn, random.Random(200+t)))
            for t in range(4))
        print(f"sequential n={nn} scans={scans}: splay={smean:.4f} median={smed} "
              f"balanced={statistics.mean(d+1 for d in bdn):.4f} treap={treap_avg:.4f}")
    lst = list(range(n)); pos = {k: i for i, k in enumerate(lst)}
    # exact MTF sequential via list ops, 2 scans (O(n^2) moves in C, fine)
    total = 0; cnt = 0
    for _ in range(2):
        for k in range(n):
            i = lst.index(k); total += i+1; cnt += 1
            lst.pop(i); lst.insert(0, k)
    print(f"mtf sequential n={n} 2scans avg_pos={total/cnt:.2f}")

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

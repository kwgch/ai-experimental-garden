"""exp330: splay cost including rotations + optimal BST comparison
(Uncertainty329). Hypothesis: rotations == depth exactly (each rotation
lifts the node one level), so total(w=1) = 2*depth+1.
Optimal BST via Knuth DP at n=1024 for Zipf alpha 1 and 2,
vs weighted-static (weight-median) heuristic from exp327.
Center check: n, m, alpha explicit; mean/median separated.
"""
import math, random, statistics, sys
from bisect import bisect
sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp327_splay import Splay

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 330

class CountingSplay(Splay):
    def __init__(self, n):
        self.rotations = 0
        super().__init__(n)
    def _rotate(self, x):
        self.rotations += 1
        super()._rotate(x)

def depth_of(tree, x):
    d = 0
    while tree.parent[x] != -1:
        x = tree.parent[x]; d += 1
    return d

def run_access(n, keys):
    t = CountingSplay(n)
    comps, rots, mismatch = [], [], 0
    for k in keys:
        dep = depth_of(t, k)
        before = t.rotations
        t.access(k)
        r = t.rotations - before
        if r != dep: mismatch += 1
        comps.append(dep + 1); rots.append(r)
    return comps, rots, mismatch

def zipf_keys(n, alpha, m, rng):
    w = [1.0 / (i + 1) ** alpha for i in range(n)]
    tot = sum(w); cdf = []
    s = 0.0
    for x in w:
        s += x / tot; cdf.append(s)
    return [bisect(cdf, rng.random()) for _ in range(m)]

def weighted_static_cost(weights):
    # weight-median recursive tree, expected depth+1
    n = len(weights)
    prefix = [0.0]
    for w in weights: prefix.append(prefix[-1] + w)
    total = 0.0
    stack = [(0, n - 1, 1)]
    while stack:
        lo, hi, dep = stack.pop()
        if lo > hi: continue
        target = (prefix[lo] + prefix[hi + 1]) / 2
        r = bisect(prefix, target, lo, hi + 1) - 1
        r = max(lo, min(hi, r))
        total += weights[r] * dep
        stack.append((lo, r - 1, dep + 1)); stack.append((r + 1, hi, dep + 1))
    return total / prefix[n]

def optimal_bst_cost(weights):
    # Knuth DP: E[i][j] min weighted path (depth+1), weights normalized later
    n = len(weights)
    prefix = [0.0]
    for w in weights: prefix.append(prefix[-1] + w)
    E = [[0.0] * n for _ in range(n)]
    R = [[0] * n for _ in range(n)]
    for i in range(n):
        E[i][i] = weights[i]; R[i][i] = i
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best, br = None, i
            for r in range(R[i][j - 1], R[i + 1][j] + 1):
                val = (E[i][r - 1] if r > i else 0.0) + (E[r + 1][j] if r < j else 0.0)
                if best is None or val < best:
                    best, br = val, r
            E[i][j] = best + (prefix[j + 1] - prefix[i]); R[i][j] = br
    return E[0][n - 1] / prefix[n]

def main():
    rng = random.Random(SEED)
    n = 4096
    m = max(2000, int(100000 * SCALE))
    print(f"n={n} m={m} seed={SEED}")
    scenarios = {}
    scenarios["zipf1"] = zipf_keys(n, 1.0, m, rng)
    scenarios["uniform"] = [rng.randrange(n) for _ in range(m)]
    scenarios["sequential"] = [i % n for i in range(m)]
    # repeat locality q=0.9: repeat previous key w.p. 0.9 else uniform
    keys, cur = [], rng.randrange(n)
    for _ in range(m):
        if rng.random() >= 0.9: cur = rng.randrange(n)
        keys.append(cur)
    scenarios["repeat_q0.9"] = keys
    balanced = 11.003  # exp327 uniform balanced comparisons
    for name, keys in scenarios.items():
        comps, rots, mismatch = run_access(n, keys)
        mc, mr = statistics.mean(comps), statistics.mean(rots)
        total1 = mc + mr
        print(f"{name}: comp_mean={mc:.4f} comp_median={statistics.median(comps)} "
              f"rot_mean={mr:.4f} total_w1={total1:.4f} "
              f"total_w0.3={mc + 0.3*mr:.4f} mismatch={mismatch}/{m} "
              f"breakeven_w_vs_balanced={(balanced-mc)/mr if mr else float('inf'):.4f}")
    # optimal BST at n=1024 (scale down for smoke)
    nn = 1024 if SCALE >= 0.5 else 128
    for alpha in [1.0, 2.0]:
        w = [1.0 / (i + 1) ** alpha for i in range(nn)]
        opt = optimal_bst_cost(w)
        heur = weighted_static_cost(w)
        # balanced cost under same weights
        print(f"optimalBST n={nn} zipf{alpha}: optimal={opt:.4f} "
              f"weighted_static={heur:.4f} ratio={heur/opt:.4f}")
    # known-solution check: equal weights small n, optimal = balanced-ish
    w = [1.0] * 7
    print(f"check uniform n=7 optimal={optimal_bst_cost(w):.4f} (expect 17/7=2.4286)")

if __name__ == "__main__":
    main()

"""exp407: alpha-beta pruning leaf evaluations vs move ordering.
Random game tree, branching b, depth d, iid Uniform[0,1] leaves
(root=max, alternating). Modes: perfect (oracle) ordering, random,
worst (reverse oracle), noisy oracle (child value + N(0,sigma)),
discrete {0,1} leaves with random ordering.
Theory centers (script-checked before recording): perfect
b^ceil(d/2)+b^floor(d/2)-1; random effective branching b^(3/4)
(Knuth-Moore), i.e. b4d10 perfect 2047 vs random ~32768.
Alternative mechanism: independent cutoffs would give sqrt-scale
for random ordering too. Report mean/median/sd (node counts are
skewed; mean is the headline, median shown separately).
"""
import random, statistics, sys

def node_values(leaves, b, d):
    vals = [None] * (d + 1)
    vals[d] = leaves
    for dep in range(d - 1, -1, -1):
        child = vals[dep + 1]
        f = max if dep % 2 == 0 else min
        vals[dep] = [f(child[b * i:b * i + b]) for i in range(len(child) // b)]
    return vals

def alphabeta(leaves, vals, b, d, mode, rng, sigma=0.1):
    count = [0]
    def ab(dep, i, alpha, beta):
        if dep == d:
            count[0] += 1
            return leaves[i]
        is_max = dep % 2 == 0
        kids = list(range(b * i, b * i + b))
        cv = vals[dep + 1]
        if mode == "perfect":
            kids.sort(key=lambda j: cv[j], reverse=is_max)
        elif mode == "worst":
            kids.sort(key=lambda j: cv[j], reverse=not is_max)
        elif mode == "noisy":
            kids.sort(key=lambda j: cv[j] + rng.gauss(0, sigma), reverse=is_max)
        elif mode == "random":
            rng.shuffle(kids)
        else:
            raise ValueError(mode)
        if is_max:
            v = -1e100
            for j in kids:
                v = max(v, ab(dep + 1, j, alpha, beta))
                alpha = max(alpha, v)
                if alpha >= beta:
                    break
            return v
        v = 1e100
        for j in kids:
            v = min(v, ab(dep + 1, j, alpha, beta))
            beta = min(beta, v)
            if alpha >= beta:
                break
        return v
    root = ab(0, 0, -1e100, 1e100)
    assert root == vals[0][0], (root, vals[0][0])
    return count[0]

def run_condition(b, d, mode, reps, seed, discrete=False):
    counts = []
    for r in range(reps):
        rng = random.Random(seed + 1009 * r)
        if discrete:
            leaves = [float(rng.randrange(2)) for _ in range(b ** d)]
        else:
            leaves = [rng.random() for _ in range(b ** d)]
        vals = node_values(leaves, b, d)
        counts.append(alphabeta(leaves, vals, b, d, mode, rng))
    return counts

def show(label, counts):
    m = statistics.mean(counts)
    print(f"{label}: mean={m:.1f} median={statistics.median(counts):.1f} "
          f"sd={statistics.pstdev(counts):.1f} min={min(counts)} max={max(counts)} reps={len(counts)}")
    return m

def run(scale=1.0):
    def reps(n):
        return max(2, int(n * scale))
    print("theory: perfect b^ceil(d/2)+b^floor(d/2)-1; random eff.branch b^(3/4)")
    m6 = show("b4 d6 random", run_condition(4, 6, "random", reps(64), 40701))
    show("b4 d6 perfect", run_condition(4, 6, "perfect", reps(64), 40701))
    m8p = show("b4 d8 perfect", run_condition(4, 8, "perfect", reps(32), 40702))
    m8r = show("b4 d8 random", run_condition(4, 8, "random", reps(32), 40702))
    show("b4 d8 worst", run_condition(4, 8, "worst", reps(8), 40702))
    show("b4 d8 noisy0.1", run_condition(4, 8, "noisy", reps(32), 40702))
    m8d = show("b4 d8 discrete random", run_condition(4, 8, "random", reps(32), 40703, discrete=True))
    m10p = show("b4 d10 perfect", run_condition(4, 10, "perfect", reps(8), 40704))
    m10r = show("b4 d10 random", run_condition(4, 10, "random", reps(8), 40704))
    show("b2 d16 perfect", run_condition(2, 16, "perfect", reps(32), 40705))
    m2r = show("b2 d16 random", run_condition(2, 16, "random", reps(32), 40705))
    print(f"ratios: d10 random/perfect={m10r/m10p:.2f} eff_b_d8={m8r**(1/8):.3f} "
          f"eff_b_d10={m10r**(1/10):.3f} d10/d6 random={m10r/m6:.1f} "
          f"discrete/continuous d8={m8d/m8r:.3f} b2d16 eff={m2r**(1/16):.3f}")

if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

"""exp781: random set cover - greedy/optimum ratio typical vs worst case ln n.
Universe n=24, m=90 random sets (each element in a set w.p. p=0.12) plus all
singletons (feasibility). Optimum exact by branch-and-bound decision search
(can k sets cover?) after dominated-set removal. Alternative mechanisms:
static largest-first and random-order take-if-adds. Robustness: p=0.25, 0.06.
"""
import math, random, statistics as st

def gen_instance(rng, n, m, p, weights=None):
    sets = []
    for _ in range(m):
        mask = 0
        for i in range(n):
            pi = p if weights is None else min(0.95, p * weights[i])
            if rng.random() < pi:
                mask |= 1 << i
        sets.append(mask)
    sets.extend(1 << i for i in range(n))  # singletons guarantee feasibility
    return sets

def greedy(sets, full):
    covered, gains = 0, []
    while covered != full:
        best_gain, best = -1, 0
        for s in sets:
            g = bin(s & ~covered).count("1")
            if g > best_gain:
                best_gain, best = g, s
        covered |= best
        gains.append(best_gain)
    return len(gains), gains

def static_greedy(sets, full):
    covered, cnt = 0, 0
    for s in sorted(sets, key=lambda s: -bin(s).count("1")):
        if s & ~covered:
            covered |= s; cnt += 1
            if covered == full:
                break
    return cnt

def random_order(rng, sets, full):
    order = sets[:]
    rng.shuffle(order)
    covered, cnt = 0, 0
    for s in order:
        if s & ~covered:
            covered |= s; cnt += 1
            if covered == full:
                break
    return cnt

def remove_dominated(sets):
    uniq = list(dict.fromkeys(s for s in sets if s))
    keep = []
    for i, a in enumerate(uniq):
        if any(i != j and a | b == b for j, b in enumerate(uniq)):
            continue  # a subset of b: a never needed in an unweighted cover
        keep.append(a)
    return keep

def can_cover(sets, full, k, node_cap=200000):
    """Decision: can k sets cover full? Returns (bool, nodes, capped)."""
    covering = {}
    nodes = [0]
    def dfs(covered, left):
        if covered == full:
            return True
        if left == 0:
            return False
        nodes[0] += 1
        if nodes[0] > node_cap:
            return False
        uncovered = full & ~covered
        n_unc = bin(uncovered).count("1")
        gains = sorted((bin(s & uncovered).count("1") for s in sets), reverse=True)
        if sum(gains[:left]) < n_unc:
            return False
        # branch on uncovered element covered by fewest sets
        best_elem, best_list = None, None
        u = uncovered
        while u:
            bit = u & -u
            lst = covering.get(bit)
            if lst is None:
                lst = [s for s in sets if s & bit]
                covering[bit] = lst
            if best_list is None or len(lst) < len(best_list):
                best_elem, best_list = bit, lst
                if len(lst) <= 2:
                    break
            u ^= bit
        cands = sorted(best_list, key=lambda s: -bin(s & uncovered).count("1"))
        return any(dfs(covered | s, left - 1) for s in cands)
    ok = dfs(0, k)
    return ok, nodes[0], nodes[0] > node_cap

def optimum(sets, full, upper):
    """Exact optimum given greedy upper bound. Returns (opt, capped, nodes)."""
    eff = remove_dominated(sets)
    maxsize = max(bin(s).count("1") for s in eff)
    lb = math.ceil(bin(full).count("1") / maxsize)
    total_nodes = 0
    for k in range(lb, upper):
        ok, nodes, capped = can_cover(eff, full, k)
        total_nodes += nodes
        if capped:
            return upper, True, total_nodes  # unresolved: report upper, flag it
        if ok:
            return k, False, total_nodes
    return upper, False, total_nodes

def run_condition(name, n, m, p, reps, seed, weights_fn=None):
    rng = random.Random(seed)
    full = (1 << n) - 1
    ratios, greedys, opts, statics, randoms = [], [], [], [], []
    maxsizes, lbs, last1, capped, nodes_list = [], [], 0, 0, []
    for _ in range(reps):
        w = weights_fn(rng, n) if weights_fn else None
        sets = gen_instance(rng, n, m, p, w)
        g, gains = greedy(sets, full)
        opt, cap, nodes = optimum(sets, full, g)
        capped += cap; nodes_list.append(nodes)
        ratios.append(g / opt); greedys.append(g); opts.append(opt)
        statics.append(static_greedy(sets, full))
        randoms.append(random_order(rng, sets, full))
        ms = max(bin(s).count("1") for s in sets)
        maxsizes.append(ms); lbs.append(math.ceil(n / ms))
        last1 += gains[-1] == 1
    rs = sorted(ratios)
    se = st.pstdev(ratios) / math.sqrt(reps)
    print(f"{name}: reps={reps} greedy mean={st.fmean(greedys):.3f} median={sorted(greedys)[reps//2]} "
          f"opt mean={st.fmean(opts):.3f} P(opt<=4)={sum(o<=4 for o in opts)/reps:.3f} "
          f"ratio mean={st.fmean(ratios):.4f} (SE {se:.4f}) median={rs[reps//2]:.3f} "
          f"p90={rs[int(0.9*reps)]:.3f} max={rs[-1]:.3f} "
          f"P(greedy=opt)={sum(g==o for g,o in zip(greedys,opts))/reps:.3f} "
          f"P(ratio>=1.4)={sum(r>=1.4 for r in ratios)/reps:.4f}")
    print(f"  static mean={st.fmean(statics):.3f} (static-greedy={st.fmean(statics)-st.fmean(greedys):+.3f}) "
          f"random-order mean={st.fmean(randoms):.3f} median={sorted(randoms)[reps//2]} "
          f"maxsize mean={st.fmean(maxsizes):.3f} countingLB mean={st.fmean(lbs):.3f} "
          f"opt/LB={st.fmean(opts)/st.fmean(lbs):.3f} lastgain1 frac={last1/reps:.3f} "
          f"capped={capped} nodes mean={st.fmean(nodes_list):.0f} max={max(nodes_list)}")
    return ratios

def main():
    run_condition("main n24 m90 p0.12", 24, 90, 0.12, 800, 781)
    run_condition("robust p0.25", 24, 90, 0.25, 400, 782)
    run_condition("robust p0.06", 24, 90, 0.06, 400, 783)

if __name__ == "__main__":
    main()

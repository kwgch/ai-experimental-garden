"""exp135: random 3-SAT threshold vs first-moment bound.

First moment: E[#solutions] = 2^n (7/8)^(alpha n) = 1 at
alpha = ln2 / -ln(7/8) = 5.19.  The actual satisfiability threshold
is alpha_c ~ 4.267: at alpha=4.8 the expected number of solutions is
still exp(0.054 n) yet almost all instances are UNSAT (solutions
cluster and vanish together).  DPLL node counts near the threshold
have a heavy tail, so mean and median must be reported separately.
Robustness: 2-SAT has exact threshold alpha=1 (SCC check).
"""
import math
import random
import statistics
import sys
import time

NODE_CAP = 200000


class Censored(Exception):
    pass


def gen_3sat(n, m, rng):
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        clauses.append(tuple(v if rng.random() < 0.5 else ~v for v in vs))
    return clauses


def clause_masks(clauses):
    out = []
    for c in clauses:
        pos = neg = 0
        for lit in c:
            if lit >= 0:
                pos |= 1 << lit
            else:
                neg |= 1 << (~lit)
        out.append((pos, neg))
    return out


def dpll(clauses, n):
    """Return (sat, nodes). Unit propagation + static occurrence order."""
    masks = clause_masks(clauses)
    occ = [0] * n
    pos_occ = [0] * n
    for c in clauses:
        for lit in c:
            v = lit if lit >= 0 else ~lit
            occ[v] += 1
            if lit >= 0:
                pos_occ[v] += 1
    order = sorted(range(n), key=lambda v: -occ[v])
    nodes = [0]

    def solve(tmask, fmask):
        nodes[0] += 1
        if nodes[0] > NODE_CAP:
            raise Censored
        # unit propagation
        while True:
            assigned = tmask | fmask
            unit = None
            all_sat = True
            for pos, neg in masks:
                if (pos & tmask) or (neg & fmask):
                    continue
                all_sat = False
                un = (pos | neg) & ~assigned
                if un == 0:
                    return False
                if un & (un - 1) == 0:
                    unit = un
                    unit_pos = bool(pos & un)
                    break
            if unit is None:
                break
            if unit_pos:
                tmask |= unit
            else:
                fmask |= unit
        if all_sat:
            return True
        assigned = tmask | fmask
        for v in order:
            if not (assigned >> v) & 1:
                break
        else:
            return False
        bit = 1 << v
        first_true = pos_occ[v] * 2 >= occ[v]
        if first_true:
            return solve(tmask | bit, fmask) or solve(tmask, fmask | bit)
        return solve(tmask, fmask | bit) or solve(tmask | bit, fmask)

    return solve(0, 0), nodes[0]


def brute_sat(clauses, n):
    for a in range(1 << n):
        ok = True
        for c in clauses:
            if not any(((a >> (lit if lit >= 0 else ~lit)) & 1) == (lit >= 0)
                       for lit in c):
                ok = False
                break
        if ok:
            return True
    return False


def gen_2sat(n, m, rng):
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 2)
        clauses.append(tuple(v if rng.random() < 0.5 else ~v for v in vs))
    return clauses


def sat_2sat(clauses, n):
    # literal index: 2v = false literal (not x_v), 2v+1 = x_v; neg flips LSB
    def idx(lit):
        v = lit if lit >= 0 else ~lit
        return 2 * v + (1 if lit >= 0 else 0)
    g = [[] for _ in range(2 * n)]
    gr = [[] for _ in range(2 * n)]
    for a, b in clauses:
        ia, ib = idx(a), idx(b)
        g[ia ^ 1].append(ib)
        gr[ib].append(ia ^ 1)
        g[ib ^ 1].append(ia)
        gr[ia].append(ib ^ 1)
    seen = [False] * (2 * n)
    order = []
    for s in range(2 * n):
        if seen[s]:
            continue
        stack = [(s, 0)]
        while stack:
            v, i = stack[-1]
            if i == 0:
                if seen[v]:
                    stack.pop()
                    continue
                seen[v] = True
            if i < len(g[v]):
                stack[-1] = (v, i + 1)
                if not seen[g[v][i]]:
                    stack.append((g[v][i], 0))
            else:
                order.append(v)
                stack.pop()
    comp = [-1] * (2 * n)
    label = 0
    for s in reversed(order):
        if comp[s] >= 0:
            continue
        stack = [s]
        comp[s] = label
        while stack:
            v = stack.pop()
            for w in gr[v]:
                if comp[w] < 0:
                    comp[w] = label
                    stack.append(w)
        label += 1
    return all(comp[2 * v] != comp[2 * v + 1] for v in range(n))


def run_3sat(n, alpha, trials, seed):
    rng = random.Random(seed)
    m = round(alpha * n)
    sats = censored = 0
    nodes = []
    for _ in range(trials):
        clauses = gen_3sat(n, m, rng)
        try:
            sat, nd = dpll(clauses, n)
        except Censored:
            censored += 1
            continue
        sats += sat
        nodes.append(nd)
    done = trials - censored
    p = sats / done if done else float("nan")
    se = math.sqrt(p * (1 - p) / done) if done else float("nan")
    nodes.sort()
    mean = statistics.fmean(nodes)
    med = statistics.median(nodes)
    q90 = nodes[int(0.9 * (len(nodes) - 1))]
    print(f"3SAT n={n} alpha={alpha} m={m} trials={trials} censored={censored} "
          f"psat={p:.4f} SE={se:.4f} nodes_mean={mean:.1f} nodes_med={med:.1f} "
          f"mean/med={mean/med:.3f} q90={q90} max={nodes[-1]}", flush=True)
    return p, mean, med


def main():
    t0 = time.time()
    n, trials = 50, 250
    results = {}
    for alpha in (3.8, 4.0, 4.267, 4.5, 4.8, 5.2):
        results[alpha] = run_3sat(n, alpha, trials, seed=135000 + int(alpha * 1000))
    # alpha50 by linear interpolation of psat
    alphas = sorted(results)
    alpha50 = None
    for a1, a2 in zip(alphas, alphas[1:]):
        p1, p2 = results[a1][0], results[a2][0]
        if p1 >= 0.5 >= p2 and p1 > p2:
            alpha50 = a1 + (a2 - a1) * (p1 - 0.5) / (p1 - p2)
    print(f"alpha50_interp={alpha50}")
    print(f"med_nodes_ratio_4.267/3.8={results[4.267][2]/results[3.8][2]:.3f}")
    # replication at threshold, different seed
    run_3sat(n, 4.267, trials, seed=999135)
    # 2-SAT robustness
    for alpha in (0.8, 1.0, 1.2):
        rng = random.Random(135500 + int(alpha * 100))
        nn, tt = 400, 400
        sats = sum(sat_2sat(gen_2sat(nn, round(alpha * nn), rng), nn)
                   for _ in range(tt))
        p = sats / tt
        print(f"2SAT n={nn} alpha={alpha} trials={tt} psat={p:.4f} "
              f"SE={math.sqrt(p*(1-p)/tt):.4f}", flush=True)
    print(f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

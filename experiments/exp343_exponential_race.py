"""exp343: exponential race / Gumbel top-k weighted sampling without replacement.

Keys: A-ES u**(1/w) (larger wins), Gumbel log w + g (larger wins),
exponential race Exp(rate=w) (smaller wins). All give Plackett-Luce in
exact arithmetic; floating point breaks A-ES at large dynamic range.
Scale via env EXP343_SCALE (smoke).
"""
import itertools, math, os, random, statistics

SCALE = float(os.environ.get("EXP343_SCALE", "1"))

def reps(n):
    return max(50, int(n * SCALE))

def gumbel_keys(rng, weights):
    return [math.log(w) - math.log(-math.log(rng.random())) for w in weights]

def aes_keys(rng, weights):
    return [rng.random() ** (1.0 / w) for w in weights]

def topk(keys, k):
    return sorted(range(len(keys)), key=lambda i: (-keys[i], i))[:k]

def exact_pl_sets(weights, k):
    """Exact Plackett-Luce probability of each unordered top-k set,
    by enumerating ordered draws (sequential renormalisation)."""
    n = len(weights)
    out = {}
    for order in itertools.permutations(range(n), k):
        p, remaining = 1.0, sum(weights)
        for i in order:
            p *= weights[i] / remaining
            remaining -= weights[i]
        s = frozenset(order)
        out[s] = out.get(s, 0.0) + p
    return out

def tv(emp, exact):
    keys = set(emp) | set(exact)
    return 0.5 * sum(abs(emp.get(s, 0.0) - exact.get(s, 0.0)) for s in keys)

def main():
    rng = random.Random(1343)
    # Q1/Q2/Q8: Zipf n=100
    w = [1.0 / (i + 1) for i in range(100)]
    R = reps(20000)
    c1 = c10 = 0
    ranks10 = []
    for _ in range(R):
        keys = gumbel_keys(rng, w)
        order = sorted(range(100), key=lambda i: -keys[i])
        if order[0] == 0: c1 += 1
        if order[0] == 9: c10 += 1
        ranks10.append(order.index(9) + 1)
    print(f"zipf n=100 reps={R} top1_i1={c1/R:.4f} theory={1/sum(w):.4f} "
          f"se={math.sqrt(0.193*0.807/R):.4f}")
    print(f"zipf top1_i10={c10/R:.4f} theory={w[9]/sum(w):.4f}")
    erank = 1 + sum(w[j] / (w[j] + w[9]) for j in range(100) if j != 9)
    print(f"zipf rank_i10 mean={statistics.mean(ranks10):.2f} theory={erank:.2f} "
          f"median={statistics.median(ranks10):.1f} sd={statistics.stdev(ranks10):.2f}")
    # alt seed robustness for top1_i1
    rng2 = random.Random(999343)
    c = sum(1 for _ in range(R) if topk(gumbel_keys(rng2, w), 1)[0] == 0)
    print(f"zipf top1_i1 altseed={c/R:.4f}")

    # Q3/Q4: small exact PL vs race vs dedup
    ws = [8.0, 4.0, 2.0, 1.0, 1.0, 1.0]
    exact = exact_pl_sets(ws, 3)
    R = reps(60000)
    emp, emp_dedup = {}, {}
    tot = sum(ws)
    for _ in range(R):
        s = frozenset(topk(gumbel_keys(rng, ws), 3))
        emp[s] = emp.get(s, 0.0) + 1.0 / R
        seen = []
        while len(seen) < 3:
            x, acc = rng.random() * tot, 0.0
            for i, wi in enumerate(ws):
                acc += wi
                if x < acc:
                    if i not in seen: seen.append(i)
                    break
        s = frozenset(seen)
        emp_dedup[s] = emp_dedup.get(s, 0.0) + 1.0 / R
    print(f"small n=6 k=3 reps={R} TV_race_vs_exactPL={tv(emp, exact):.4f} "
          f"TV_dedup_vs_exactPL={tv(emp_dedup, exact):.4f} sets={len(exact)}")

    # Q5/Q6: dynamic range 1 vs 999 x 1e-9
    wbig = [1.0] + [1e-9] * 999
    R = reps(4000)
    for name, keyfn in [("aes", aes_keys), ("gumbel", gumbel_keys)]:
        inc1 = inc0 = 0
        for _ in range(R):
            t = topk(keyfn(rng, wbig), 10)
            inc0 += 0 in t
            inc1 += 1 in t
        print(f"dynrange {name} reps={R} inc_index0={inc0/R:.4f} inc_index1={inc1/R:.4f} "
              f"theory_index1~{9/999:.4f}")
    # moderate range 1e-4 robustness
    wmod = [1.0] + [1e-4] * 999
    for name, keyfn in [("aes", aes_keys), ("gumbel", gumbel_keys)]:
        inc1 = sum(1 for _ in range(R) if 1 in topk(keyfn(rng, wmod), 10))
        print(f"dynrange1e-4 {name} inc_index1={inc1/R:.4f}")

    # Q7: equal weights scaled by 1e-9 (scale invariance)
    weq = [1e-9] * 1000
    for name, keyfn in [("aes", aes_keys), ("gumbel", gumbel_keys)]:
        inc0 = sum(1 for _ in range(R) if 0 in topk(keyfn(rng, weq), 10))
        print(f"equal_scaled1e-9 {name} reps={R} inc_index0={inc0/R:.4f} theory=0.01")
    # equal weights unscaled control
    weq1 = [1.0] * 1000
    inc0 = sum(1 for _ in range(R) if 0 in topk(aes_keys(rng, weq1), 10))
    print(f"equal_unscaled aes inc_index0={inc0/R:.4f} theory=0.01")

if __name__ == "__main__":
    main()

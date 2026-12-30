"""exp601 transfer A x B: random permutation cycles.

Motif B (summary-statistic separation, exp595 Hawkes size-biased mean 100
vs cluster median 2) carried to an untouched substrate, with motif A:
which "typical" you mean decides the answer by a factor ~67.

Theory: #cycles mean H_n; pooled count-weighted cycle length has
P(len=k) ~ 1/(k H_n) so median ~ sqrt(n) e^{-gamma/2}; the cycle
containing element 1 is exactly uniform on 1..n (size-biased view).
Largest cycle fraction -> Golomb-Dickman 0.6243, median e^{-1/2},
P(largest > n/2) = sum_{k>n/2} 1/k exactly (disjoint events).
Alternative mechanism: random mapping (cyclic fraction sqrt(pi/(2n))).
Robustness: Ewens theta=2 via CRP (element fraction ~ Beta(1,2)).
"""
import math, random, statistics

GAMMA = 0.5772156649015329

def cycle_lengths(perm):
    n = len(perm); seen = bytearray(n); out = []
    for i in range(n):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = 1; j = perm[j]; L += 1
            out.append(L)
    return out

def elem_cycle_len(perm):
    j, L = 0, 0
    while True:
        j = perm[j]; L += 1
        if j == 0:
            return L

def exact_p_largest_over_half(n):
    return sum(1.0 / k for k in range(n // 2 + 1, n + 1))

def mapping_cyclic_fraction(n, rng):
    f = [rng.randrange(n) for _ in range(n)]
    indeg = [0] * n
    for v in f:
        indeg[v] += 1
    stack = [i for i in range(n) if indeg[i] == 0]
    removed = 0
    while stack:
        u = stack.pop(); removed += 1
        v = f[u]; indeg[v] -= 1
        if indeg[v] == 0:
            stack.append(v)
    return (n - removed) / n

def crp(theta, n, rng):
    """Return (#tables, size of table containing customer 1)."""
    sizes = [1]
    for i in range(1, n):
        if rng.random() < theta / (theta + i):
            sizes.append(1)
        else:
            r = rng.randrange(i); acc = 0
            for t, s in enumerate(sizes):
                acc += s
                if r < acc:
                    sizes[t] += 1; break
    return len(sizes), sizes[0]

def main():
    rng = random.Random(601)
    n, reps = 10000, 4000
    ncyc, pooled, elem, largest, fixed, nofix, nosmall = [], [], [], [], 0, 0, 0
    base = list(range(n))
    for _ in range(reps):
        perm = base[:]; rng.shuffle(perm)
        lens = cycle_lengths(perm)
        ncyc.append(len(lens)); pooled.extend(lens)
        elem.append(elem_cycle_len(perm))
        largest.append(max(lens) / n)
        fp = lens.count(1); fixed += fp
        nofix += fp == 0
        nosmall += all(L > 10 for L in lens)
    H = sum(1.0 / k for k in range(1, n + 1))
    print(f"n={n} reps={reps}")
    print(f"ncyc mean={statistics.mean(ncyc):.4f} median={statistics.median(ncyc)} H_n={H:.4f} sd={statistics.pstdev(ncyc):.3f}")
    print(f"pooled count-weighted median len={statistics.median(pooled)} mean={statistics.mean(pooled):.1f} theory median={math.sqrt(n)*math.exp(-GAMMA/2):.1f} mean={n/H:.1f}")
    print(f"element cycle mean={statistics.mean(elem):.1f} median={statistics.median(elem)} theory mean={(n+1)/2}")
    print(f"median ratio elem/count={statistics.median(elem)/statistics.median(pooled):.1f}")
    print(f"largest frac mean={statistics.mean(largest):.4f} median={statistics.median(largest):.4f} P(>0.5)={sum(x>0.5 for x in largest)/reps:.4f} exact={exact_p_largest_over_half(n):.4f}")
    print(f"fixed mean={fixed/reps:.4f} P(nofix)={nofix/reps:.4f} P(no cycle<=10)={nosmall/reps:.4f}")
    fr = [mapping_cyclic_fraction(n, rng) for _ in range(1000)]
    print(f"random mapping cyclic frac mean={statistics.mean(fr):.5f} median={statistics.median(fr):.5f} theory={math.sqrt(math.pi/(2*n)):.5f}")
    th, nn, rr = 2.0, 2000, 2000
    res = [crp(th, nn, rng) for _ in range(rr)]
    print(f"CRP theta=2 n={nn} reps={rr} tables mean={statistics.mean(a for a,_ in res):.3f} theory={sum(th/(th+i) for i in range(nn)):.3f} "
          f"elem frac mean={statistics.mean(b/nn for _,b in res):.4f} median={statistics.median(b/nn for _,b in res):.4f}")

if __name__ == "__main__":
    main()

"""Exp058: continued-fraction partial quotients, Gauss-Kuzmin convergence.

x ~ U(0,1); iterate the Gauss map x -> frac(1/x), partial quotients a_n.
Theory: P(a1=1)=1/2 exactly; a_n -> Gauss-Kuzmin P(a=k)=log2(1+1/(k(k+2))),
P(a>=k)=log2(1+1/k), tail ~1/(k ln2) so E[a] is infinite and the sample
mean grows like log2(N). Geometric mean -> Khinchin constant 2.685452...
Robustness: x drawn from the invariant density 1/((1+x) ln2) via x=2^U-1
should give Gauss-Kuzmin already at a1.
Alternative mechanism: iid geometric digits matched on P(a=1)=0.415 would
give P(a>=10)=0.585^9=0.008, vs Gauss-Kuzmin 0.1375.
"""
import math
import random
import statistics
import sys


def partial_quotients(x, n):
    out = []
    for _ in range(n):
        if x <= 0.0:
            break
        inv = 1.0 / x
        a = int(inv)
        out.append(a)
        x = inv - a
    return out


def gk_pmf(k):
    return math.log2(1.0 + 1.0 / (k * (k + 2)))


def gk_tail(k):
    return math.log2(1.0 + 1.0 / k)


def run(trials=200000, seed=58058):
    rng = random.Random(seed)
    a1 = a2 = a5 = a20_1 = a20_ge10 = 0
    a20 = []
    log_sum = 0.0
    log_cnt = 0
    for _ in range(trials):
        x = rng.random()
        while x == 0.0:
            x = rng.random()
        qs = partial_quotients(x, 30)
        # pad with the last value if the orbit hit 0 exactly (prob ~0)
        while len(qs) < 30:
            qs.append(qs[-1])
        a1 += qs[0] == 1
        a2 += qs[1] == 1
        a5 += qs[4] == 1
        a20_1 += qs[19] == 1
        a20_ge10 += qs[19] >= 10
        a20.append(qs[19])
        for q in qs[5:30]:
            log_sum += math.log(q)
            log_cnt += 1
    n = trials
    print(f"trials={n} seed={seed}")
    print(f"P(a1=1)={a1/n:.4f} (exact 0.5)")
    print(f"P(a2=1)={a2/n:.4f} P(a5=1)={a5/n:.4f} P(a20=1)={a20_1/n:.4f} "
          f"(Gauss-Kuzmin {gk_pmf(1):.4f})")
    print(f"P(a20>=10)={a20_ge10/n:.4f} (GK tail {gk_tail(10):.4f}, "
          f"iid-geometric alt {(1-gk_pmf(1))**9:.4f})")
    print(f"a20 median={statistics.median(a20)} mean={statistics.mean(a20):.3f} "
          f"max={max(a20)}")
    print(f"pooled geometric mean a6..a30={math.exp(log_sum/log_cnt):.4f} "
          f"(Khinchin 2.6855)")
    # sample-mean growth with N: independent batches
    for batch_n, bseed in [(10000, 581), (160000, 582)]:
        brng = random.Random(bseed)
        s = 0
        for _ in range(batch_n):
            x = brng.random() or 0.5
            qs = partial_quotients(x, 20)
            s += qs[19] if len(qs) >= 20 else qs[-1]
        print(f"a20 sample mean N={batch_n}: {s/batch_n:.3f} "
              f"(log2 N={math.log2(batch_n):.2f})")
    # robustness: invariant density start
    irng = random.Random(583)
    inv1 = 0
    for _ in range(n):
        x = 2.0 ** irng.random() - 1.0
        if x <= 0.0:
            x = 0.5
        inv1 += partial_quotients(x, 1)[0] == 1
    print(f"invariant-start P(a1=1)={inv1/n:.4f} "
          f"diff uniform-invariant={a1/n - inv1/n:.4f} (theory 0.0850)")


if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    run(trials=max(1000, int(200000 * scale)))

"""Exp056: greedy increasing subsequence length k vs log n (Uncertainty60).

Exact equivalent process: current accepted value x; waiting time to the
next accepted element is Geometric(p=1-x) (counting the success), and
the accepted value is Uniform(x, 1). First element: wait 1, value U.
Stop when cumulative wait exceeds n.
"""
import math, random, statistics, sys

def greedy_len_equiv(n, rng):
    wait_total = 1
    if n < 1:
        return 0
    x = rng.random()
    k = 1
    while True:
        p = 1.0 - x
        # Geometric(p) support {1,2,...}: floor(log(1-U)/log(1-p))+1
        u = rng.random()
        w = int(math.log1p(-u) / math.log(x)) + 1 if x > 0 else 1
        wait_total += w
        if wait_total > n:
            return k
        x = x + p * rng.random()
        k += 1

def greedy_len_direct(seq):
    k = 0; x = -1.0
    for v in seq:
        if v > x:
            x = v; k += 1
    return k

def run(n, trials, seed):
    rng = random.Random(seed)
    ks = [greedy_len_equiv(n, rng) for _ in range(trials)]
    m = statistics.mean(ks); sd = statistics.pstdev(ks)
    print(f"greedy n={n} mean={m:.4f} sd={sd:.4f} se={sd/len(ks)**0.5:.4f} "
          f"mean-log_n={m-math.log(n):.4f} trials={trials}")
    return m, sd

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(100, int(x * scale))
    means = {}
    for n, trials, seed in [(100, 40000, 56001), (1000, 40000, 56002),
                            (10000, 40000, 56003), (100000, 40000, 56004)]:
        means[n], _ = run(n, t(trials), seed)
    run(10000, t(20000), 56005)  # second seed
    print(f"increment n10000->100000={means[100000]-means[10000]:.4f} "
          f"(log10={math.log(10):.4f})")

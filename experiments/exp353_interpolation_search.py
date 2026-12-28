"""exp353: interpolation search probe counts vs key distribution.
n=50000 sorted keys, 5000 queries, bisect_left probe count.
Distributions: uniform / exponential / power3 a_i=(i/n)^3 / sqrt / quantized.
Alternative mechanism: binary search (distribution-invariant ~log2 n).
Centre check: n, reps, mean/median/q90/max separated (mean may be tail-made).
"""
import bisect, math, random
from statistics import mean, median

def interp_probes(a, x):
    lo, hi = 0, len(a)          # invariant: a[:lo] < x <= a[hi:]
    probes = 0
    while lo < hi:
        probes += 1
        alo = a[lo]
        ahi = a[hi-1]
        if ahi <= alo:
            pos = lo
        else:
            frac = (x - alo) / (ahi - alo)
            pos = lo + int(frac * (hi - 1 - lo))
            pos = max(lo, min(hi - 1, pos))
        if a[pos] < x:
            lo = pos + 1
        else:
            hi = pos
    return probes, lo

def binary_probes(a, x):
    lo, hi = 0, len(a); probes = 0
    while lo < hi:
        probes += 1
        mid = (lo + hi) // 2
        if a[mid] < x: lo = mid + 1
        else: hi = mid
    return probes, lo

def q90(v):
    s = sorted(v); return s[min(len(s)-1, int(0.9*len(s)))]

def summarise(name, vals):
    print(f"  {name}: mean={mean(vals):.3f} median={median(vals):.1f} "
          f"q90={q90(vals)} max={max(vals)} frac>100={mean([v>100 for v in vals]):.4f}")
    return mean(vals)

def run(scale=1.0):
    n = int(50000*scale); reps = int(5000*scale)
    rng = random.Random(353)
    print(f"n={n} queries={reps} log2n={math.log2(n):.2f} log2log2n={math.log2(math.log2(n)):.2f}")
    cases = {}
    cases["uniform"] = (sorted(rng.random() for _ in range(n)),
                        [rng.random() for _ in range(reps)])
    cases["exponential"] = (sorted(rng.expovariate(1.0) for _ in range(n)),
                            [rng.expovariate(1.0) for _ in range(reps)])
    cases["power3"] = ([(i/n)**3 for i in range(n)],
                       [rng.random() for _ in range(reps)])
    cases["sqrt"] = ([math.sqrt(i/n) for i in range(n)],
                     [rng.random() for _ in range(reps)])
    cases["quantized1000"] = (sorted(math.floor(rng.random()*1000)/1000 for _ in range(n)),
                              [rng.random() for _ in range(reps)])
    means = {}
    for name, (a, qs) in cases.items():
        vals = [interp_probes(a, x)[0] for x in qs]
        means[name] = summarise(f"interp {name}", vals)
        bvals = [binary_probes(a, x)[0] for x in qs]
        summarise(f"binary {name}", bvals)
    for name in ("exponential", "power3", "sqrt", "quantized1000"):
        print(f"  ratio mean {name}/uniform = {means[name]/means['uniform']:.3f}")
    # seed robustness for uniform + power3 headline
    for seed in (354, 355):
        r2 = random.Random(seed)
        a = sorted(r2.random() for _ in range(n)); qs = [r2.random() for _ in range(reps)]
        print(f"  seed{seed} uniform interp mean={mean([interp_probes(a,x)[0] for x in qs]):.3f}")
        a3 = cases["power3"][0]; qs3 = [r2.random() for _ in range(reps)]
        v3 = [interp_probes(a3, x)[0] for x in qs3]
        print(f"  seed{seed} power3 interp mean={mean(v3):.3f} median={median(v3):.1f}")

if __name__ == "__main__":
    import sys
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

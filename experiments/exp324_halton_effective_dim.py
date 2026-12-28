"""exp324: Halton vs MC by ANOVA order / effective dimension. Shared points per rep."""
import math, random, statistics, sys

PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89]

def radical_inverse(i, base):
    f = 1.0 / base; r = 0.0
    while i > 0:
        r += f * (i % base); i //= base; f /= base
    return r

def halton(n, d, shift):
    return [[(radical_inverse(i, PRIMES[j]) + shift[j]) % 1.0 for j in range(d)]
            for i in range(1, n + 1)]

def mc_pts(n, d, rng):
    return [[rng.random() for _ in range(d)] for _ in range(n)]

# functions: name -> (f, truth(d))
FUNCS = {
    "product": (lambda p: math.prod(p), lambda d: 0.5 ** d),
    "max": (lambda p: max(p), lambda d: d / (d + 1)),
    "box08": (lambda p: 1.0 if all(x < 0.8 for x in p) else 0.0, lambda d: 0.8 ** d),
    "halfspace": (lambda p: 1.0 if sum(p) < len(p) / 2 else 0.0, lambda d: 0.5),
    "pairwise": (lambda p: (sum(p) ** 2 - sum(x * x for x in p)) / (len(p) * (len(p) - 1)) if len(p) > 1 else p[0],
                 lambda d: 0.25),
    "exp_mean": (lambda p: math.exp(sum(p) / len(p)), lambda d: ((math.exp(1.0 / d) - 1) * d) ** d),
}

def run_d(d, n, reps, seed, funcs=None):
    funcs = funcs or list(FUNCS)
    rng = random.Random(seed)
    errs = {m: {f: [] for f in funcs} for m in ("mc", "halton")}
    for _ in range(reps):
        for m in ("mc", "halton"):
            pts = mc_pts(n, d, rng) if m == "mc" else halton(n, d, [rng.random() for _ in range(d)])
            for f in funcs:
                fn, truth = FUNCS[f]
                est = sum(fn(p) for p in pts) / n
                errs[m][f].append(est - truth(d))
    for f in funcs:
        out = {}
        for m in ("mc", "halton"):
            e = errs[m][f]
            rmse = math.sqrt(sum(x * x for x in e) / len(e))
            med = statistics.median(abs(x) for x in e)
            out[m] = rmse
            print(f"d={d} N={n} reps={reps} {f} {m}: RMSE={rmse:.6g} med|err|={med:.6g} bias={statistics.mean(e):.3g}")
        print(f"d={d} N={n} {f} ratio halton/mc={out['halton']/out['mc']:.5f}")
    return errs

def main(scale=1.0):
    n = int(4096 * scale); reps = max(10, int(100 * scale))
    print(f"scale={scale} N={n} reps={reps}")
    for d in (2, 5, 10, 20):
        run_d(d, n, reps, 3240 + d)
    # N scaling for product d10
    run_d(10, int(16384 * scale), max(10, int(50 * scale)), 3299, funcs=["product"])

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

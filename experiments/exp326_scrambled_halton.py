"""exp326: digit-scrambled Halton vs shifted Halton vs MC (Uncertainty326).

Same functions as exp324. Scramble: independent random digit permutation
per dimension and digit position, plus random shift.
Alternative: scrambling destroys low discrepancy (all ratios ~1).
"""
import math, random, statistics, sys

PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89]
FUNCS = ["product", "max", "box08", "halfspace", "pairwise", "exp_mean"]

def truth(f, d):
    return {"product": 0.5 ** d, "max": d / (d + 1), "box08": 0.8 ** d,
            "halfspace": 0.5, "pairwise": 0.25,
            "exp_mean": ((math.exp(1.0 / d) - 1) * d) ** d}[f]

def radical_inverse(i, base):
    f = 1.0 / base; r = 0.0
    while i > 0:
        r += f * (i % base); i //= base; f /= base
    return r

def digits_of(i, base, ndig):
    ds = []
    for _ in range(ndig):
        ds.append(i % base); i //= base
    return ds

def halton_cols(n, d):
    return [[radical_inverse(i, PRIMES[j]) for i in range(1, n + 1)] for j in range(d)]

def scrambled_cols(n, d, rng):
    cols = []
    for j in range(d):
        b = PRIMES[j]
        ndig = 1
        while b ** ndig <= n:
            ndig += 1
        perms = []
        for _ in range(ndig):
            p = list(range(b)); rng.shuffle(p); perms.append(p)
        weights = [b ** -(k + 1) for k in range(ndig)]
        col = []
        for i in range(1, n + 1):
            ds = digits_of(i, b, ndig)
            col.append(sum(perms[k][ds[k]] * weights[k] for k in range(ndig)))
        cols.append(col)
    return cols

def eval_cols(cols, d):
    """cols: d columns of length n, already shifted into [0,1). Returns func means."""
    n = len(cols[0])
    tot = {f: 0.0 for f in FUNCS}
    for p in zip(*cols):
        s = sum(p)
        tot["product"] += math.prod(p)
        tot["max"] += max(p)
        tot["box08"] += 1.0 if all(x < 0.8 for x in p) else 0.0
        tot["halfspace"] += 1.0 if s < d / 2 else 0.0
        tot["pairwise"] += (s * s - sum(x * x for x in p)) / (d * (d - 1))
        tot["exp_mean"] += math.exp(s / d)
    return {f: tot[f] / n for f in FUNCS}

def run_d(d, n, reps, seed):
    rng = random.Random(seed)
    base_cols = halton_cols(n, d)
    errs = {m: {f: [] for f in FUNCS} for m in ("mc", "shifted", "scrambled")}
    for _ in range(reps):
        mc = [[rng.random() for _ in range(n)] for _ in range(d)]
        shift = [rng.random() for _ in range(d)]
        shifted = [[(x + shift[j]) % 1.0 for x in base_cols[j]] for j in range(d)]
        scr_raw = scrambled_cols(n, d, rng)
        shift2 = [rng.random() for _ in range(d)]
        scrambled = [[(x + shift2[j]) % 1.0 for x in scr_raw[j]] for j in range(d)]
        for m, cols in (("mc", mc), ("shifted", shifted), ("scrambled", scrambled)):
            est = eval_cols(cols, d)
            for f in FUNCS:
                errs[m][f].append(est[f] - truth(f, d))
    for f in FUNCS:
        rmse = {}
        for m in errs:
            e = errs[m][f]
            rmse[m] = math.sqrt(sum(x * x for x in e) / len(e))
        e = errs["scrambled"][f]
        print(f"d={d} N={n} reps={reps} {f}: mc={rmse['mc']:.6g} "
              f"shifted_ratio={rmse['shifted']/rmse['mc']:.5f} "
              f"scrambled_ratio={rmse['scrambled']/rmse['mc']:.5f} "
              f"scr_bias={statistics.mean(e):.3g} scr_med|err|={statistics.median(abs(x) for x in e):.6g}")
    return errs

def main(scale=1.0):
    n = int(4096 * scale); reps = max(10, int(100 * scale))
    print(f"scale={scale} N={n} reps={reps}")
    for d in (10, 20):
        run_d(d, n, reps, 3260 + d)
    run_d(20, int(16384 * scale), max(10, int(50 * scale)), 3299)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

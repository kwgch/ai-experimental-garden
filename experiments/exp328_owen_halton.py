"""exp328: Owen nested-scrambled Halton vs digit-scrambled Halton vs MC
(Uncertainty328). Same functions as exp324/326: product, max, box08,
pairwise. Owen: digit permutation at position k depends on the prefix
of higher-significance original digits (nested), plus random shift.
Alternative: nested structure does not matter, Owen ~ digit scramble.
"""
import math, random, statistics, sys

PRIMES = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89]
FUNCS = ["product", "max", "box08", "pairwise"]

def truth(f, d):
    return {"product": 0.5**d, "max": d/(d+1), "box08": 0.8**d,
            "pairwise": 0.25}[f]

def ndigits(base, n):
    nd = 1
    while base**nd <= n:
        nd += 1
    return nd

def digits_table(n, base, nd):
    """digits[i][k] for i in 1..n, k=0 least significant."""
    table = []
    for i in range(1, n+1):
        ds = []; x = i
        for _ in range(nd):
            ds.append(x % base); x //= base
        table.append(ds)
    return table

def digit_scrambled_col(table, base, nd, rng):
    perms = []
    for _ in range(nd):
        p = list(range(base)); rng.shuffle(p); perms.append(p)
    weights = [base**-(k+1) for k in range(nd)]
    return [sum(perms[k][ds[k]]*weights[k] for k in range(nd)) for ds in table]

def owen_col(table, base, nd, rng):
    """Nested scramble: perm at digit k keyed by prefix value i mod base^k
    (the lower k original digits)."""
    weights = [base**-(k+1) for k in range(nd)]
    perm_cache = {}
    col = []
    for idx, ds in enumerate(table):
        i = idx + 1
        val = 0.0; prefix = 0; place = 1
        for k in range(nd):
            key = (k, prefix)
            perm = perm_cache.get(key)
            if perm is None:
                perm = list(range(base)); rng.shuffle(perm)
                perm_cache[key] = perm
            val += perm[ds[k]]*weights[k]
            prefix += ds[k]*place; place *= base
        col.append(val)
    return col

def mc_theory_sd(f, d, n):
    """Exact MC estimator sd; sample MC RMSE for product is heavy-tailed
    across seeds, so ratios need this stable denominator too."""
    if f == "product":
        var = (1/3)**d - (1/4)**d
    elif f == "max":
        var = d/(d+2) - (d/(d+1))**2
    elif f == "box08":
        p = 0.8**d; var = p*(1-p)
    else:  # pairwise, Hoeffding decomposition
        var = 1/(12*d) + 2/(d*(d-1)*144)
    return math.sqrt(var/n)

def eval_cols(cols, d):
    n = len(cols[0])
    tot = {f: 0.0 for f in FUNCS}
    for p in zip(*cols):
        s = sum(p)
        tot["product"] += math.prod(p)
        tot["max"] += max(p)
        tot["box08"] += 1.0 if all(x < 0.8 for x in p) else 0.0
        tot["pairwise"] += (s*s - sum(x*x for x in p))/(d*(d-1))
    return {f: tot[f]/n for f in FUNCS}

def run_d(d, n, reps, seed):
    rng = random.Random(seed)
    tables = []
    for j in range(d):
        b = PRIMES[j]; nd = ndigits(b, n)
        tables.append((b, nd, digits_table(n, b, nd)))
    errs = {m: {f: [] for f in FUNCS} for m in ("mc", "digit", "owen")}
    for _ in range(reps):
        mc = [[rng.random() for _ in range(n)] for _ in range(d)]
        digit = []
        for (b, nd, table) in tables:
            col = digit_scrambled_col(table, b, nd, rng)
            sh = rng.random()
            digit.append([(x+sh) % 1.0 for x in col])
        owen = []
        for (b, nd, table) in tables:
            col = owen_col(table, b, nd, rng)
            sh = rng.random()
            owen.append([(x+sh) % 1.0 for x in col])
        for m, cols in (("mc", mc), ("digit", digit), ("owen", owen)):
            est = eval_cols(cols, d)
            for f in FUNCS:
                errs[m][f].append(est[f]-truth(f, d))
    for f in FUNCS:
        rmse = {}
        for m in errs:
            e = errs[m][f]
            rmse[m] = math.sqrt(sum(x*x for x in e)/len(e))
        e = errs["owen"][f]
        th = mc_theory_sd(f, d, n)
        print(f"d={d} N={n} reps={reps} {f}: mc={rmse['mc']:.6g} mc_theory={th:.6g} "
              f"digit_ratio={rmse['digit']/rmse['mc']:.5f} "
              f"owen_ratio={rmse['owen']/rmse['mc']:.5f} "
              f"digit_ratio_theory={rmse['digit']/th:.5f} "
              f"owen_ratio_theory={rmse['owen']/th:.5f} "
              f"owen_bias={statistics.mean(e):.3g} "
              f"owen_med|err|={statistics.median(abs(x) for x in e):.6g}")
    return errs

def main(scale=1.0):
    n = int(4096*scale); reps = max(10, int(60*scale))
    print(f"scale={scale} N={n} reps={reps}")
    for d in (10, 20):
        run_d(d, n, reps, 3280+d)
    run_d(20, int(16384*scale), max(8, int(24*scale)), 3399)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

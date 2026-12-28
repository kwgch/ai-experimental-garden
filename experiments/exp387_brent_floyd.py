"""exp387: Brent vs Floyd cycle detection eval counts.
Random mapping trajectory (first repeat -> mu, lam), then run actual
Floyd/Brent on the rho graph f(i)=i+1, f(mu+lam-1)=mu, counting f-evals.
Robustness: random permutation (mu=0, lam uniform 1..n), deterministic cases.
"""
import os, random, statistics, math

SCALE = float(os.environ.get("SCALE", "1"))

def make_f(mu, lam):
    last = mu + lam - 1
    def f(i):
        return mu if i == last else i + 1
    return f

def floyd_evals(mu, lam):
    f = make_f(mu, lam)
    tort = f(0); hare = f(f(0)); evals = 3
    while tort != hare:
        tort = f(tort); hare = f(f(hare)); evals += 3
    return evals

def brent_evals(mu, lam):
    f = make_f(mu, lam)
    power = 1; lam_seen = 1
    tort = 0; hare = f(0); evals = 1
    while tort != hare:
        if power == lam_seen:
            tort = hare; power *= 2; lam_seen = 0
        hare = f(hare); lam_seen += 1; evals += 1
    return evals

def floyd_formula(mu, lam):
    # closed form of floyd_evals; equivalence tested for small mu/lam
    t = math.ceil(mu / lam) * lam if mu > 0 else lam
    return 3 * t

def brent_formula(mu, lam):
    # closed form of brent_evals; equivalence tested for small mu/lam
    k = 0
    while not ((2 ** k - 1) >= mu and (2 ** k) >= lam):
        k += 1
    return (2 ** k - 1) + lam

def summ(name, vals):
    m = statistics.mean(vals); med = statistics.median(vals)
    se = statistics.pstdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    print(f"{name} mean={m:.4f} median={med:.4f} se={se:.4f} n={len(vals)}", flush=True)
    return m, med, se

def main():
    n = 1 << 20
    reps = max(50, int(6000 * SCALE))
    rng = random.Random(387)
    mus, lams, fs, bs, ratios = [], [], [], [], []
    for r in range(reps):
        seen = {}
        x = rng.randrange(n); i = 0
        while x not in seen:
            seen[x] = i; i += 1; x = rng.randrange(n)
        mu = seen[x]; lam = i - mu
        fe = floyd_evals(mu, lam); be = brent_evals(mu, lam)
        mus.append(mu / math.sqrt(n)); lams.append(lam / math.sqrt(n))
        fs.append(fe / math.sqrt(n)); bs.append(be / math.sqrt(n))
        ratios.append(be / fe)
        if (r + 1) % 2000 == 0:
            print(f"mapping progress {r+1}/{reps}", flush=True)
    print(f"random_mapping n={n} reps={reps}")
    summ("mu_over_sqrtn", mus); summ("lam_over_sqrtn", lams)
    summ("rho_over_sqrtn", [a + b for a, b in zip(mus, lams)])
    fm, _, _ = summ("floyd_over_sqrtn", fs)
    bm, _, _ = summ("brent_over_sqrtn", bs)
    summ("paired_ratio", ratios)
    print(f"ratio_of_means={bm/fm:.4f}", flush=True)

    reps_p = max(50, int(4000 * SCALE))
    rng = random.Random(388)
    fs, bs, ratios = [], [], []
    for _ in range(reps_p):
        lam = rng.randint(1, n)
        fe = floyd_formula(0, lam); be = brent_formula(0, lam)  # closed form, equivalence in tests
        fs.append(fe / n); bs.append(be / n); ratios.append(be / fe)
    print(f"permutation n={n} reps={reps_p}")
    fm, _, _ = summ("perm_floyd_over_n", fs)
    bm, _, _ = summ("perm_brent_over_n", bs)
    summ("perm_paired_ratio", ratios)
    print(f"perm_ratio_of_means={bm/fm:.4f}", flush=True)

    for mu, lam in [(0, n), (500000, 1000), (0, 1000), (100000, 100000)]:
        fe = floyd_formula(mu, lam); be = brent_formula(mu, lam)
        print(f"det mu={mu} lam={lam} floyd={fe} brent={be} ratio={be/fe:.4f}", flush=True)

if __name__ == "__main__":
    main()

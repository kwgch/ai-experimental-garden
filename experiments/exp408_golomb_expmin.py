"""exp408 (Uncertainty408): m selection criterion for adaptive Golomb
on mixture-geometric gaps (90% Geom mean1 + 10% Geom mean1000, as exp406).
Posterior-mean m (exp406) vs m minimising the EXACT expected Golomb
length under the posterior predictive mixture. Closed form per component
(r=mu/(mu+1)): E[floor(X/m)] = r^m/(1-r^m); remainder bits b-1/b with
P(X mod m < cutoff) = (1-r^cutoff)/(1-r^m), cutoff=2^b-m.
Script-checked centers: m*(pip=0.1)=59 (E 7.766 vs post-m70 8.397),
m*(0.5)=503 (plateau), m*(1)=693. m*(pip) is precomputed on a pip grid
(flat near optimum, so grid lookup error is negligible) for speed.
Robustness: misspecified component (assumed mu_big=100, true 1000)
in both posterior update and m choice.
"""
import bisect, math, random, statistics, sys

def pmf(x, mu): return (1.0 / (mu + 1)) * (mu / (mu + 1)) ** x

def golomb_len(x, m):
    q, r = divmod(x, m)
    if m == 1: return q + 1
    b = (m - 1).bit_length(); cutoff = (1 << b) - m
    return q + 1 + (b - 1 if r < cutoff else b)

def exp_len_mix(pip, m, mu1=1.0, mu2=1000.0):
    tot = 0.0
    for w, mu in ((1 - pip, mu1), (pip, mu2)):
        if w == 0: continue
        r = mu / (mu + 1); rm = r ** m
        e = rm / (1 - rm) + 1
        if m > 1:
            b = (m - 1).bit_length(); cut = (1 << b) - m
            p_small = (1 - r ** cut) / (1 - rm) if cut > 0 else 0.0
            e += (b - 1) * p_small + b * (1 - p_small)
        tot += w * e
    return tot

def best_m(pip, mu2=1000.0, mmax=1400):
    return min(range(1, mmax + 1), key=lambda m: exp_len_mix(pip, m, 1.0, mu2))

def make_grid(mu2):
    pts = ([i * 0.0005 for i in range(41)] + [0.02 + i * 0.002 for i in range(91)]
           + [0.2 + i * 0.005 for i in range(121)] + [0.8 + i * 0.002 for i in range(91)]
           + [0.98 + i * 0.0005 for i in range(41)])
    pts = sorted(set(round(p, 6) for p in pts if 0 <= p <= 1))
    return pts, [best_m(p, mu2, 1400 if mu2 > 500 else 300) for p in pts]

GRID_OK = make_grid(1000.0)
GRID_MIS = make_grid(100.0)

def lookup(grid, pip):
    pts, ms = grid
    i = bisect.bisect_left(pts, pip)
    if i == 0: return ms[0]
    if i >= len(pts): return ms[-1]
    return ms[i] if pts[i] - pip < pip - pts[i - 1] else ms[i - 1]

def gen_gap(rng, mu):
    return int(math.log(1.0 - rng.random()) / math.log(mu / (mu + 1)))

def post_update(pip, x, mu2):
    lo = (math.log(pip / (1 - pip))
          + (-math.log(mu2 + 1) + x * math.log(mu2 / (mu2 + 1)))
          - (-math.log(2) + x * math.log(0.5)))
    return 1.0 / (1.0 + math.exp(-lo)) if lo > -700 else 0.0

def run_one(n, Lb, rng):
    b = 1.0 / Lb; a = b / 9.0
    if Lb < 1.12:
        a, b = 0.1, 0.9
    big = rng.random() < 0.1
    pi = pi_mis = 0.1
    tot = dict(post=0.0, expmin=0.0, gamma=0.0, hmm=0.0, misspec=0.0)
    for _ in range(n):
        x = gen_gap(rng, 1000.0 if big else 1.0)
        pip = pi * (1 - b) + (1 - pi) * a
        pip_mis = pi_mis * (1 - b) + (1 - pi_mis) * a
        mu_pred = (1 - pip) * 1.0 + pip * 1000.0
        m_post = max(1, min(693, round(mu_pred * math.log(2))))
        tot["post"] += golomb_len(x, m_post)
        tot["expmin"] += golomb_len(x, lookup(GRID_OK, pip))
        tot["misspec"] += golomb_len(x, lookup(GRID_MIS, pip_mis))
        tot["gamma"] += 2 * (x + 1).bit_length() - 1
        px = (1 - pip) * pmf(x, 1.0) + pip * pmf(x, 1000.0)
        tot["hmm"] += -math.log2(px)
        pi = post_update(pip, x, 1000.0)
        pi_mis = post_update(pip_mis, x, 100.0)
        if big:
            if rng.random() < b: big = False
        else:
            if rng.random() < a: big = True
    return {k: v / n for k, v in tot.items()}

def run(scale=1.0):
    n = int(100000 * scale); reps = 4
    print(f"n={n} reps={reps} exact m*(0.1)={best_m(0.1)} m*(0.5)={best_m(0.5)} "
          f"m*(1.0)={best_m(1.0)} E*(0.1)={exp_len_mix(0.1, best_m(0.1)):.3f}")
    for Lb in (1.11, 30, 100, 300, 1000):
        rows = [run_one(n, Lb, random.Random(40800 + 97 * r + int(Lb))) for r in range(reps)]
        s = " ".join(f"{k}={statistics.mean([row[k] for row in rows]):.3f}"
                     f"(sd{statistics.pstdev([row[k] for row in rows]):.3f})"
                     for k in ("post", "expmin", "gamma", "hmm", "misspec"))
        def pd(k1, k2):
            d = [row[k1] - row[k2] for row in rows]
            return f"{statistics.mean(d):+.3f}(sd{statistics.pstdev(d):.3f})"
        print(f"Lb={Lb} {s} paired expmin-post={pd('expmin','post')} "
              f"expmin-gamma={pd('expmin','gamma')} expmin-hmm={pd('expmin','hmm')} "
              f"misspec-expmin={pd('misspec','expmin')}")

if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

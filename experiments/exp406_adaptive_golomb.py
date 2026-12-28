"""exp406 (Uncertainty405): adaptive coding of mixture-geometric gaps.
90% Geom(mean1) + 10% Geom(mean1000), gap x>=0.
Static: gamma 3.868, best Golomb m59 7.766, marginal entropy 3.400,
oracle-component Golomb 2.944 (exact, exp403/derivation).
Questions: iid adaptation (naive prev-gap m, posterior-mean m, HMM predictive
arithmetic ideal length) and persistent regimes (big-component mean run Lb):
Golomb adaptation switch penalty is linear in gap (unary), arithmetic
predictive penalty logarithmic. Where does adaptive Golomb cross gamma?
"""
import math, random, statistics, sys

COMPS = [(0.9, 1.0), (0.1, 1000.0)]  # weight, mean

def pmf(x, mu): return (1.0 / (mu + 1)) * (mu / (mu + 1)) ** x

def golomb_len(x, m):
    q, r = divmod(x, m)
    if m == 1: return q + 1
    b = (m - 1).bit_length(); cutoff = (1 << b) - m
    return q + 1 + (b - 1 if r < cutoff else b)

def gen_gap(rng, mu):
    # geometric mean mu, support x>=0: P(X>=x)=(mu/(mu+1))^x
    return int(math.log(1.0 - rng.random()) / math.log(mu / (mu + 1)))

def run_one(n, Lb, rng):
    # Markov component: b=P(big->small)=1/Lb, a=P(small->big)=b/9 (stationary .1)
    b = 1.0 / Lb; a = b / 9.0
    if Lb < 1.12:  # iid: a=.1,b=.9
        a, b = 0.1, 0.9
    big = rng.random() < 0.1
    pi = 0.1  # posterior P(big) after previous gap
    prev = 1
    tot = dict(naive=0.0, post_golomb=0.0, hmm=0.0, gamma=0.0, static59=0.0)
    naive_lens = []
    for _ in range(n):
        x = gen_gap(rng, 1000.0 if big else 1.0)
        # predictive pi' before seeing x
        pip = pi * (1 - b) + (1 - pi) * a
        # naive prev-gap Golomb
        m_naive = max(1, min(2048, round(prev * math.log(2))))
        ln = golomb_len(x, m_naive); tot["naive"] += ln; naive_lens.append(ln)
        # posterior-mean Golomb
        mu_pred = (1 - pip) * 1.0 + pip * 1000.0
        m_post = max(1, min(693, round(mu_pred * math.log(2))))
        tot["post_golomb"] += golomb_len(x, m_post)
        # HMM predictive ideal arithmetic length
        px = (1 - pip) * pmf(x, 1.0) + pip * pmf(x, 1000.0)
        tot["hmm"] += -math.log2(px)
        tot["gamma"] += 2 * (x + 1).bit_length() - 1
        tot["static59"] += golomb_len(x, 59)
        # posterior update (odds form, stable)
        # log-odds update (pmf ratio underflows for large x)
        lo = math.log(pip / (1 - pip)) + (-math.log(1001) + x * math.log(1000/1001)) - (-math.log(2) + x * math.log(0.5))
        pi = 1.0 / (1.0 + math.exp(-lo)) if lo > -700 else 0.0
        prev = x
        # component transition
        if big:
            if rng.random() < b: big = False
        else:
            if rng.random() < a: big = True
    naive_lens.sort()
    return {k: v / n for k, v in tot.items()}, naive_lens[n // 2]

def run(scale=1.0):
    n = int(200000 * scale); reps = 4
    print(f"n={n} reps={reps} mixture 90% mu1 + 10% mu1000")
    print("exact static: gamma3.868 golomb59=7.766 marginalH=3.400 oracleGolomb=2.944 naive_iid=86.07 post_iid_m70=8.397")
    for Lb in (1.11, 3, 10, 30, 100, 300, 1000):
        rows, meds = [], []
        for r in range(reps):
            row, med = run_one(n, Lb, random.Random(40600 + 97 * r + int(Lb)))
            rows.append(row); meds.append(med)
        s = " ".join(f"{k}={statistics.mean([row[k] for row in rows]):.3f}(sd{statistics.pstdev([row[k] for row in rows]):.3f})"
                     for k in ("naive", "post_golomb", "hmm", "gamma", "static59"))
        d1=[row["post_golomb"]-row["gamma"] for row in rows]
        d2=[row["post_golomb"]-row["hmm"] for row in rows]
        print(f"Lb={Lb} {s} naive_median={statistics.mean(meds):.1f} paired post-gamma={statistics.mean(d1):.3f}(sd{statistics.pstdev(d1):.3f}) post-hmm={statistics.mean(d2):.3f}(sd{statistics.pstdev(d2):.3f})")

if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

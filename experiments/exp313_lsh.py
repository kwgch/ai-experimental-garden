"""exp313: LSH (random hyperplane) sign agreement, AND-OR amplification,
and the far-candidate inflation E[p(theta)^K] vs (1/2)^K.

Exact reductions used:
- For a pair at angle theta, one random hyperplane agrees in sign with
  prob p = 1 - theta/pi. With q=e1, x=c e1+sqrt(1-c^2) e2 and Gaussian
  hyperplane normal a, only (a1,a2) matter: sign(a1) vs sign(c a1+s a2).
- Distinct hyperplanes are iid, so K-bit table match prob is p^K exactly.
- A uniformly random far point in R^d has cos c with c^2 ~ Beta(1/2,(d-1)/2),
  sign symmetric. Candidate indicator given c: 1-(1-p(c)^K)^L.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def p_of_cos(c):
    return 1.0 - math.acos(max(-1.0, min(1.0, c))) / math.pi

def p_hat(cos, trials, rng):
    s = math.sqrt(1.0 - cos * cos)
    agree = 0
    for _ in range(trials):
        a1 = rng.gauss(0, 1); a2 = rng.gauss(0, 1)
        if (a1 > 0) == (cos * a1 + s * a2 > 0):
            agree += 1
    return agree / trials

def recall_sim(cos, K, L, trials, rng):
    p = p_of_cos(cos)
    hit = 0
    for _ in range(trials):
        ok = False
        for _t in range(L):
            if all(rng.random() < p for _ in range(K)):
                ok = True; break
        hit += ok
    return hit / trials

def expected_pK(d, K, ngrid=20001):
    # numeric integral over c with density prop (1-c^2)^((d-3)/2)
    # substitute c=cos(theta): density prop sin(theta)^(d-2), theta in [0,pi]
    tot = 0.0; wsum = 0.0
    for i in range(ngrid):
        th = math.pi * (i + 0.5) / ngrid
        w = math.sin(th) ** (d - 2)
        tot += w * (1.0 - th / math.pi) ** K
        wsum += w
    return tot / wsum

def candidate_sim(d, K, L, N, trials, rng):
    means = []
    for _ in range(trials):
        cnt = 0
        for _i in range(N):
            c2 = rng.betavariate(0.5, (d - 1) / 2.0)
            c = math.sqrt(c2) * (1 if rng.random() < 0.5 else -1)
            pk = p_of_cos(c) ** K
            if rng.random() < 1.0 - (1.0 - pk) ** L:
                cnt += 1
        means.append(cnt)
    return statistics.mean(means), statistics.pstdev(means) / math.sqrt(len(means))

def main():
    rng = random.Random(20261228)
    trials_p = max(2000, int(200000 * SCALE))
    for cos in (0.9, 0.7, 0.5, 0.0, -0.5):
        ph = p_hat(cos, trials_p, rng)
        se = math.sqrt(ph * (1 - ph) / trials_p)
        print(f"p_hat cos={cos}: {ph:.5f} (theory {p_of_cos(cos):.5f}, SE {se:.5f})")
    trials_r = max(50, int(2000 * SCALE))
    for cos, K, L in ((0.9, 12, 20), (0.7, 12, 20), (0.9, 1, 2), (0.9, 20, 66)):
        r = recall_sim(cos, K, L, trials_r, rng)
        p = p_of_cos(cos)
        print(f"recall cos={cos} K={K} L={L}: sim {r:.4f} theory {1-(1-p**K)**L:.4f}")
    for d in (8, 64, 256):
        for K in (8, 12, 16, 20):
            epk = expected_pK(d, K)
            print(f"E[p^K] d={d} K={K}: {epk:.6g} inflation vs 2^-K: {epk * 2**K:.4f}")
    N = 5000
    trials_c = max(4, int(40 * SCALE))
    for d, K, L in ((64, 12, 20), (8, 12, 20), (256, 12, 20)):
        m, se = candidate_sim(d, K, L, N, trials_c, rng)
        naive = N * L * 2.0 ** (-K)
        print(f"candidates d={d} K={K} L={L} N={N}: sim mean {m:.2f} (SE {se:.2f}) naive {naive:.2f} ratio {m/naive:.3f}")
    # fixed recall 0.95, cos=0.9: choose L per K, candidate mean via E[p^K]
    p = p_of_cos(0.9)
    for K in (8, 12, 16, 20, 24):
        L = math.ceil(math.log(0.05) / math.log(1 - p ** K))
        epk = expected_pK(64, K)
        cand = N * (1 - (1 - epk) ** L)
        cand_naive = N * L * 2.0 ** (-K)
        rho = math.log(1 / p) / math.log(2)
        print(f"fixed-recall K={K} L={L} bits={K*L}: recall {1-(1-p**K)**L:.4f} "
              f"candidates corrected {cand:.3f} naive {cand_naive:.3f} rho {rho:.4f}")
    # robustness: second seed for headline candidate count
    rng2 = random.Random(777)
    m, se = candidate_sim(64, 12, 20, N, trials_c, rng2)
    print(f"candidates seed2 d=64 K=12 L=20: mean {m:.2f} (SE {se:.2f})")

if __name__ == "__main__":
    main()

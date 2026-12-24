"""Exp073: pair vs triple birthday collision thresholds, exact via EGF coefficients.

P(no bin gets >max_per_bin among k balls) = k! [x^k] prod_g (1+p_g x+... )^m_g.
Scaled coefficients c_j = j! [x^j](1+x+x^2/2)^m / m^j stay in [0,1],
combined with binomial weights (exponentiation by squaring).
"""
import math, random

def combine(c1, m1, c2, m2, K):
    """Coefficients for m1+m2 bins from scaled coefficients of each part."""
    m = m1 + m2
    q, r = m1 / m, m2 / m
    out = [0.0] * (K + 1)
    # binom(k,j) q^j r^(k-j) built row by row
    for k in range(K + 1):
        # j=0 weight
        w = r ** k
        s = w * c1[0] * c2[k] if k <= K else 0.0
        for j in range(k):
            # w(k,j) -> w(k,j+1)
            w = w * (k - j) / (j + 1) * q / r
            s += w * c1[j + 1] * c2[k - j - 1]
        out[k] = s
    return out

def scaled_coeffs(m, K, max_per_bin=2):
    """c_j = j! [x^j] (sum_{i<=max_per_bin} x^i/i!)^m / m^j for j=0..K."""
    base = [0.0] * (K + 1)
    for i in range(min(max_per_bin, K) + 1):
        base[i] = 1.0  # i! * (1/i!) / 1^i
    result, result_m = [1.0] + [0.0] * K, 0
    block, block_m = base, 1
    mm = m
    while mm:
        if mm & 1:
            if result_m == 0:
                result, result_m = block, block_m
            else:
                result = combine(result, result_m, block, block_m, K)
                result_m += block_m
        mm >>= 1
        if mm:
            block = combine(block, block_m, block, block_m, K)
            block_m *= 2
    return result

def prob_no_triple_uniform(m, k):
    return scaled_coeffs(m, k, 2)[k]

def prob_pair_collision_uniform(m, k):
    p = 1.0
    for i in range(k):
        p *= (m - i) / m
    return 1.0 - p

def hot_cold_probs(K, max_per_bin):
    """1000 hot bins (mass 0.5) + 9000 cold bins (mass 0.5): P(no bin > max)."""
    eh = scaled_coeffs(1000, K, max_per_bin)
    ec = scaled_coeffs(9000, K, max_per_bin)
    out = []
    for k in range(K + 1):
        w = 0.5 ** k  # binom(k,0) 0.5^k ; group masses are both 0.5
        s = w * eh[0] * ec[k]
        for j in range(k):
            w = w * (k - j) / (j + 1)  # q=r=0.5 ratio 1
            s += w * eh[j + 1] * ec[k - j - 1]
        out.append(s)
    return out

def first_k(probs_no, thresh=0.5):
    for k, p in enumerate(probs_no):
        if 1.0 - p >= thresh:
            return k
    return None

def mc_triple(m, k, trials, seed):
    rng = random.Random(seed)
    hits = 0
    for _ in range(trials):
        counts = {}
        hit = False
        for _ in range(k):
            b = rng.randrange(m)
            c = counts.get(b, 0) + 1
            if c >= 3:
                hit = True
                break
            counts[b] = c
        hits += hit
    return hits / trials

def main():
    m = 10000
    c = scaled_coeffs(m, 900, 2)
    k_triple = first_k(c)
    k_pair = next(k for k in range(1, 1000) if prob_pair_collision_uniform(m, k) >= 0.5)
    print(f"uniform m={m} k_pair50={k_pair} P_pair={prob_pair_collision_uniform(m,k_pair):.6f}")
    print(f"uniform m={m} k_triple50={k_triple} P_triple={1-c[k_triple]:.6f} P_triple_prev={1-c[k_triple-1]:.6f}")
    print(f"ratio={k_triple/k_pair:.4f}")
    print(f"P_triple_at_k119={1-c[119]:.6f}")
    print(f"P_pair_at_k_triple={prob_pair_collision_uniform(m,k_triple):.9f}")
    hc_pair = hot_cold_probs(160, 1)
    hc_triple = hot_cold_probs(500, 2)
    print(f"hotcold k_pair50={first_k(hc_pair)} P={1-hc_pair[first_k(hc_pair)]:.6f}")
    print(f"hotcold k_triple50={first_k(hc_triple)} P={1-hc_triple[first_k(hc_triple)]:.6f}")
    # MC cross-check at smaller m
    exact = 1 - prob_no_triple_uniform(1000, 161)
    mc = mc_triple(1000, 161, 20000, seed=73)
    se = math.sqrt(mc * (1 - mc) / 20000)
    print(f"mc_check m=1000 k=161 exact={exact:.6f} mc={mc:.6f} se={se:.6f} diff_se={abs(exact-mc)/se:.2f}")

if __name__ == "__main__":
    main()

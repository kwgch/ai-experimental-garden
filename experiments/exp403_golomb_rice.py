#!/usr/bin/env python3
"""exp403: Golomb/Rice coding of geometric gaps, and mixture breakdown.

Geometric X on {0,1,...}, mean mu, p=mu/(mu+1), P(X=k)=(1-p)p^k.
Entropy H=(mu+1)log2(mu+1)-mu log2(mu).
Golomb(m): unary floor(X/m) + truncated-binary remainder.
Closed form: E[floor(X/m)] = p^m/(1-p^m);
P(remainder < cut) = (1-p^cut)/(1-p^m), cut=2^ceil(log2 m)-m.
Alternatives coded in predictions: redundancy ~0.1 bit, Rice restriction
negligible, mean-matched single parameter adequate under mixture.
Robustness: m misestimated by x4 vs /4 (asymmetry).
Monte Carlo cross-check with mean/median separated.
"""
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def entropy(mu):
    return (mu + 1) * math.log2(mu + 1) - mu * math.log2(mu)


def golomb_expected(mu, m):
    p = mu / (mu + 1)
    pm = p ** m
    eq = pm / (1 - pm)
    if m == 1:
        return eq + 1
    b = math.ceil(math.log2(m))
    cut = (1 << b) - m
    pr = (1 - p ** cut) / (1 - pm) if cut > 0 else 0.0
    return eq + 1 + (b - 1) * pr + b * (1 - pr)


def golomb_len(k, m):
    q, r = divmod(k, m)
    if m == 1:
        return q + 1
    b = math.ceil(math.log2(m))
    cut = (1 << b) - m
    return q + 1 + (b - 1 if r < cut else b)


def gamma_len(k):
    return 2 * ((k + 1).bit_length() - 1) + 1


def gamma_expected(mu):
    p = mu / (mu + 1)
    return 1 + 2 * sum(p ** (2 ** j - 1) for j in range(1, 40))


def varint_expected(mu):
    p = mu / (mu + 1)
    return 8 + 8 * sum(p ** (128 ** j - 1) for j in range(1, 5))


def best_golomb(mu):
    lo = max(1, int(mu * 0.3))
    hi = int(mu * 2.5 + 20)
    return min(((golomb_expected(mu, m), m) for m in range(lo, hi)),
               key=lambda x: x[0])


def best_rice(mu):
    return min(((golomb_expected(mu, 2 ** j), 2 ** j) for j in range(25)),
               key=lambda x: x[0])


def main():
    print("== geometric sweep (exact closed form) ==")
    for mu in [0.5, 1, 2, 3, 5, 10, 20, 50, 100, 1000]:
        g, m = best_golomb(mu)
        r, rm = best_rice(mu)
        print(f"mu={mu} H={entropy(mu):.4f} gol={g:.4f} m={m} "
              f"red={g - entropy(mu):.4f} rice={r:.4f} rm={rm} "
              f"ricepen={r - g:.4f} varint={varint_expected(mu):.4f} "
              f"gamma={gamma_expected(mu):.4f}")
    worst_red = (0.0, None)
    worst_rice = (0.0, None)
    ngrid = int(2000 * SCALE) + 1
    for i in range(ngrid):
        mu = 10 ** (math.log10(0.5) + i * (math.log10(1000 / 0.5) / (ngrid - 1)))
        g, m = best_golomb(mu)
        r, rm = best_rice(mu)
        if mu >= 2 and g - entropy(mu) > worst_red[0]:
            worst_red = (g - entropy(mu), mu, m)
        if r - g > worst_rice[0]:
            worst_rice = (r - g, mu, rm, m)
    print(f"worst_redundancy_mu>=2={worst_red[0]:.4f} at mu={worst_red[1]:.2f} m={worst_red[2]}")
    print(f"worst_rice_penalty={worst_rice[0]:.4f} at mu={worst_rice[1]:.2f} "
          f"rice_m={worst_rice[2]} golomb_m={worst_rice[3]}")
    for mu in [100, 1000]:
        g, m = best_golomb(mu)
        print(f"m_ratio mu={mu} m={m} m/mu={m / mu:.4f}")
    print("== mixture 0.9*Geom(mu1)+0.1*Geom(mu1000) ==")
    mix = lambda f: 0.9 * f(1) + 0.1 * f(1000)
    hmix = (-(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1))
            + 0.9 * entropy(1) + 0.1 * entropy(1000))
    bg = min(((mix(lambda mu, m=m: golomb_expected(mu, m)), m)
              for m in range(1, 400)), key=lambda x: x[0])
    br = min(((mix(lambda mu, m=2 ** j: golomb_expected(mu, m)), 2 ** j)
              for j in range(12)), key=lambda x: x[0])
    gam = mix(gamma_expected)
    oracle = 0.9 * golomb_expected(1, 1) + 0.1 * golomb_expected(1000, 693) + 1
    print(f"Hmix_compknown={hmix:.4f} best_golomb={bg[0]:.4f} m={bg[1]} "
          f"best_rice={br[0]:.4f} m={br[1]} gamma={gam:.4f} "
          f"oracle_flag={oracle:.4f} gamma_minus_oracle={gam - oracle:.4f} "
          f"golomb/gamma={bg[0] / gam:.3f}")
    print("== robustness: m misestimate at mu=100 ==")
    g, m = best_golomb(100)
    small = golomb_expected(100, max(1, m // 4)) - g
    large = golomb_expected(100, m * 4) - g
    print(f"m_star={m} pen_m/4={small:.4f} pen_4m={large:.4f} ratio={small / large:.3f}")
    print("== Monte Carlo cross-check ==")
    n = int(200000 * SCALE)
    for seed in range(4):
        rng = random.Random(40300 + seed)
        # geometric mu=100 via exponential race: floor(Exp / -ln p)
        lp = -math.log(100 / 101)
        lens = [golomb_len(int(rng.expovariate(1.0) / lp), 70) for _ in range(n)]
        print(f"mc_mu100 seed={seed} mean={mean(lens):.4f} median={median(lens)} "
              f"sd={pstdev(lens):.3f} se={pstdev(lens) / math.sqrt(n):.4f}")
    for seed in range(4):
        rng = random.Random(40400 + seed)
        lens = []
        for _ in range(n):
            mu = 1 if rng.random() < 0.9 else 1000
            lp = -math.log(mu / (mu + 1))
            lens.append(gamma_len(int(rng.expovariate(1.0) / lp)))
        print(f"mc_mix_gamma seed={seed} mean={mean(lens):.4f} median={median(lens)} "
              f"sd={pstdev(lens):.3f} se={pstdev(lens) / math.sqrt(n):.4f}")


if __name__ == "__main__":
    main()

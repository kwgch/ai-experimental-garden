#!/usr/bin/env python3
"""exp796 (follow-up of exp795): prefactor growth and heterogeneity.

Chernoff/exact ratio should grow like sqrt(n) at fixed a=0.7, be
non-monotone in a at n=100, and conditional mean excess should stay
n-invariant. Heterogeneous p (half 0.3, half 0.7, same mean 0.5) should
thin the tail; its Chernoff rate comes from the Legendre transform of
the mean log-mgf. Exact heterogeneous tail via DP convolution.
"""
import math

from exp795_large_deviation import tail_exact, chernoff, gauss_cc, rel_entropy


def hetero_pmf(ps):
    pmf = [1.0]
    for p in ps:
        nxt = [0.0] * (len(pmf) + 1)
        for k, v in enumerate(pmf):
            nxt[k] += v * (1 - p)
            nxt[k + 1] += v * p
        pmf = nxt
    return pmf


def legendre_rate(ps, a):
    """sup_theta theta*a - mean_i log(1-p_i + p_i e^theta), golden search."""
    def f(theta):
        return theta * a - sum(math.log(1 - p + p * math.exp(theta))
                                for p in ps) / len(ps)
    lo, hi = -5.0, 5.0
    gr = (math.sqrt(5) - 1) / 2
    x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    for _ in range(200):
        if f(x1) < f(x2):
            lo = x1
        else:
            hi = x2
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
    return f((lo + hi) / 2)


def main():
    for n in (25, 100, 400, 1600):
        prob, cmean, cmed, atom = tail_exact(n, 0.5, int(round(0.7 * n)))
        ch, ga = chernoff(n, 0.5, 0.7), gauss_cc(n, 0.5, 0.7)
        print(f"n={n} exact={prob:.6g} chernoff/exact={ch/prob:.3f} "
              f"gauss/exact={ga/prob:.3f} cond_mean_excess={cmean:.4f} "
              f"cond_median_excess={cmed} atom={atom:.4f}")
    for a in (0.6, 0.7, 0.8, 0.9):
        prob = tail_exact(100, 0.5, int(round(a * 100)))[0]
        print(f"a_sweep a={a} chernoff/exact={chernoff(100,0.5,a)/prob:.3f}")
    ps = [0.3] * 50 + [0.7] * 50
    pmf = hetero_pmf(ps)
    hetero_tail = sum(pmf[70:])
    homo_tail = tail_exact(100, 0.5, 70)[0]
    rate = legendre_rate(ps, 0.7)
    bound = math.exp(-100 * rate)
    print(f"hetero tail={hetero_tail:.6g} homo={homo_tail:.6g} "
          f"ratio={hetero_tail/homo_tail:.4f} rate={rate:.5f} "
          f"D_homo={rel_entropy(0.7,0.5):.5f} bound={bound:.6g} "
          f"bound/exact={bound/hetero_tail:.3f} "
          f"var_hetero={sum(p*(1-p) for p in ps):.2f} var_homo=25.00")


if __name__ == "__main__":
    main()

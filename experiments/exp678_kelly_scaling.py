"""Exp678 follow-up: Kelly finite-horizon scaling, quantile-optimal f,
p-misestimation. Exact binomial throughout."""
import math
from exp677_kelly_flat_optimum import g, binom_pmf, p_beats

def quantile_optimal_f(q, n=100, p=0.6):
    """f maximizing the q-quantile of terminal wealth (exact, grid+refine).
    Quantile wealth is monotone in wins k_q, so maximize k_q ln(1+f)+(n-k_q)ln(1-f)."""
    pmf = binom_pmf(n, p); cdf, kq = 0.0, n
    for k, pr in enumerate(pmf):
        cdf += pr
        if cdf >= q:
            kq = k; break
    f_opt = (2 * kq - n) / n  # derivative zero
    return kq, max(0.0, f_opt)

def main():
    for n in (10, 100, 1000):
        print(f"N={n}: P(full beats half)={p_beats(0.2, 0.1, n):.4f}")
    for q in (0.1, 0.5, 0.9):
        kq, f = quantile_optimal_f(q)
        print(f"q={q}: k_q={kq} f_opt={f:.3f}")
    print(f"misest f=0.3 ratio={g(0.3)/g(0.2):.4f} f=0.1 ratio={g(0.1)/g(0.2):.4f}")
    for n in (100, 1000):
        pmf = binom_pmf(n, 0.6)
        pb = sum(pr for k, pr in enumerate(pmf)
                 if k * math.log(1.2) + (n - k) * math.log(0.8) < 0)
        print(f"N={n}: P_below1 full={pb:.4f}")
    # half-Kelly downside for contrast
    pmf = binom_pmf(100, 0.6)
    pb = sum(pr for k, pr in enumerate(pmf)
             if k * math.log(1.1) + (100 - k) * math.log(0.9) < 0)
    print(f"N=100 half-Kelly P_below1={pb:.4f}")

if __name__ == "__main__":
    main()

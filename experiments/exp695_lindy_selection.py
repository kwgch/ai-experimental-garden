"""exp695 transfer L: selection creates a Lindy-looking residual life.

Each individual in the mixture is memoryless (exponential), yet conditioning
on survival selects the slow type, so the conditional median residual life
jumps in a step at t* = ln(odds)/(rate gap) and then saturates.
Contrasts: homogeneous Exp (flat), intrinsic Pareto (linear, slope 1).
Analytic exact values + Monte Carlo cross-check.
"""
import math
import random
import statistics


def s_mix(t, pf=0.9, lf=1.0, ls=0.01):
    return pf * math.exp(-lf * t) + (1 - pf) * math.exp(-ls * t)


def med_res_mix(t, pf=0.9, lf=1.0, ls=0.01):
    target = 0.5 * s_mix(t, pf, lf, ls)
    lo, hi = 0.0, 1e7
    for _ in range(200):
        mid = (lo + hi) / 2
        if s_mix(t + mid, pf, lf, ls) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean_res_mix(t, pf=0.9, lf=1.0, ls=0.01):
    num = pf * math.exp(-lf * t) / lf + (1 - pf) * math.exp(-ls * t) / ls
    return num / s_mix(t, pf, lf, ls)


def med_res_pareto(t, alpha=1.5):
    return t * (2 ** (1 / alpha) - 1)


def sim_median_residual(kind, t, n=400_000, seed=1, pf=0.9):
    rng = random.Random(seed)
    res = []
    for _ in range(n):
        if kind == "exp":
            life = rng.expovariate(1.0)
        elif kind == "pareto":
            life = rng.paretovariate(1.5)  # xm=1
        elif kind == "mix":
            rate = 1.0 if rng.random() < pf else 0.01
            life = rng.expovariate(rate)
        else:
            raise ValueError(kind)
        if life > t:
            res.append(life - t)
    return statistics.median(res), len(res)


def main():
    print("analytic mixture pf=0.9: t med_res mean_res S(t)")
    for t in [0, 0.5, 1, 1.5, 2, 2.22, 2.5, 3, 4, 5, 10, 50]:
        print(f"t={t:6.2f} med={med_res_mix(t):9.3f} mean={mean_res_mix(t):9.3f} "
              f"S={s_mix(t):.5f}")
    print(f"ratio med(3)/med(2)={med_res_mix(3)/med_res_mix(2):.2f}")
    print(f"t=0 mean/med={mean_res_mix(0)/med_res_mix(0):.2f}")
    slope = math.log(med_res_mix(50) / med_res_mix(10)) / math.log(5)
    print(f"loglog slope t10->50 = {slope:.4f}")
    print(f"pareto med t10={med_res_pareto(10):.3f} t100={med_res_pareto(100):.3f}")
    print("robustness pf=0.99:")
    for t in [0, 2, 4, 4.64, 6, 10]:
        print(f"t={t:6.2f} med={med_res_mix(t, pf=0.99):9.3f} "
              f"mean={mean_res_mix(t, pf=0.99):9.3f}")
    print("Monte Carlo cross-check (n=400k):")
    for kind, t in [("exp", 10), ("pareto", 10), ("pareto", 100),
                    ("mix", 1), ("mix", 2), ("mix", 3), ("mix", 10)]:
        med, surv = sim_median_residual(kind, t, seed=7)
        print(f"{kind} t={t}: sim_med={med:.3f} survivors={surv}")
    med, surv = sim_median_residual("mix", 4, seed=8, pf=0.99)
    print(f"mix pf0.99 t=4: sim_med={med:.3f} survivors={surv}")
    med, surv = sim_median_residual("mix", 6, seed=8, pf=0.99)
    print(f"mix pf0.99 t=6: sim_med={med:.3f} survivors={surv}")
    # conditional sampling where survival is rare (unconditional sim starves):
    # Exp residual | survival is Exp(1); Pareto residual | survival at t is
    # t*(U^(-1/alpha)-1). n=200k survivors each.
    rng = random.Random(9)
    res = sorted(rng.expovariate(1.0) for _ in range(200_000))
    print(f"cond exp t10 med={res[len(res)//2]:.3f} (n=200k survivors)")
    for t in (10, 100):
        res = sorted(t * (rng.random() ** (-1 / 1.5) - 1)
                     for _ in range(200_000))
        print(f"cond pareto t{t} med={res[len(res)//2]:.3f} (n=200k survivors)")


if __name__ == "__main__":
    main()

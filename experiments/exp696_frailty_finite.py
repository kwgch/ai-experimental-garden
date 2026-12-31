"""exp696 follow-up: continuous frailty mimics intrinsic Pareto;
Weibull sqrt growth; finite-population noise on the selection step."""
import math
import random
import statistics


def med_res_gamma_frailty(t, k=1.5):
    # rate ~ Gamma(k, mean 1); marginal S(t)=(1+t/k)^-k (Lomax)
    return (k + t) * (2 ** (1 / k) - 1)


def med_res_weibull(t, k=0.5):
    # S=exp(-t^k), scale 1: (t+r)^k = t^k + ln2
    return (t ** k + math.log(2)) ** (1 / k) - t


def sim_gamma_frailty(t, k=1.5, n=400_000, seed=3):
    rng = random.Random(seed)
    res = []
    for _ in range(n):
        rate = rng.gammavariate(k, 1.0 / k)
        life = rng.expovariate(rate)
        if life > t:
            res.append(life - t)
    return statistics.median(res), len(res)


def sim_weibull(t, k=0.5, n=400_000, seed=4):
    rng = random.Random(seed)
    res = []
    for _ in range(n):
        life = rng.weibullvariate(1.0, k)
        if life > t:
            res.append(life - t)
    return statistics.median(res), len(res)


def finite_population(n=10_000, t=10.0, pf=0.99, reps=200, seed=5):
    rng = random.Random(seed)
    meds, survs = [], []
    for _ in range(reps):
        res = []
        for _ in range(n):
            rate = 1.0 if rng.random() < pf else 0.01
            life = rng.expovariate(rate)
            if life > t:
                res.append(life - t)
        survs.append(len(res))
        if res:
            meds.append(statistics.median(res))
    return meds, survs


def main():
    print("gamma frailty k=1.5 analytic med_res:")
    for t in [0, 1, 10, 100]:
        print(f"t={t}: {med_res_gamma_frailty(t):.3f}")
    for k in [0.5, 3.0]:
        print(f"gamma k={k} slope={2**(1/k)-1:.3f} med t10={med_res_gamma_frailty(10,k):.3f}")
    med, surv = sim_gamma_frailty(100)
    print(f"sim gamma k1.5 t100 med={med:.3f} survivors={surv}")
    print("weibull k=0.5 analytic med_res:")
    for t in [0, 1, 10, 100]:
        print(f"t={t}: {med_res_weibull(t):.3f}")
    med, surv = sim_weibull(100)
    print(f"sim weibull t100 med={med:.3f} survivors={surv}")
    meds, survs = finite_population()
    print(f"finite N=10000 pf0.99 t10: survivors mean={statistics.mean(survs):.1f} "
          f"sd={statistics.pstdev(survs):.1f} min={min(survs)} max={max(survs)}")
    print(f"empirical med_res mean={statistics.mean(meds):.2f} "
          f"median={statistics.median(meds):.2f} sd={statistics.pstdev(meds):.2f} "
          f"p10={sorted(meds)[len(meds)//10]:.2f} p90={sorted(meds)[9*len(meds)//10]:.2f}")


if __name__ == "__main__":
    main()

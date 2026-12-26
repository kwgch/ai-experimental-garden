"""exp156 (follow-up, Uncertainty156): SIR infectious-period shape sweep.

R0=2 fixed, infectious period Gamma(shape k, mean 1). Offspring is
Negative Binomial(mean R0, dispersion k); major-outbreak probability is
its survival probability, interpolating geometric (k=1, 0.5) and Poisson
(k=inf, z=0.7968). Conditional final size should stay z for all k.
Alternative mechanism: final size also moves with k.
Contact construction: each infected i has period T_i; a susceptible
escapes generation with prob exp(-beta * sum(T_i) / N), beta=R0.
Summary quantities separated: p_major / conditional mean / unconditional
mean / median. Position count: N=2000 individuals.
"""
import math
import random
import statistics
import sys

N = 2000
R0 = 2.0


def final_size_z(r0):
    z = 0.5
    for _ in range(200):
        z = 1.0 - math.exp(-r0 * z)
    return z


def nb_survival(r0, k):
    lo, hi = 1e-12, 0.999999
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - mid - (1 + r0 * mid / k) ** (-k) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sir_gamma(k, rng, n=N, i0=1):
    s, i, total = n - i0, i0, i0
    while i > 0 and s > 0:
        hazard = R0 * sum(rng.gammavariate(k, 1.0 / k)
                          for _ in range(i)) / n
        p_inf = 1.0 - math.exp(-hazard)
        if hasattr(rng, "binomialvariate"):
            new = rng.binomialvariate(s, p_inf)
        else:
            new = sum(1 for _ in range(s) if rng.random() < p_inf)
        s -= new
        total += new
        i = new
    return total


def summarize(label, totals, n=N):
    fracs = [t / n for t in totals]
    major = [f for f in fracs if f > 0.05]
    p_major = len(major) / len(fracs)
    se_p = math.sqrt(p_major * (1 - p_major) / len(fracs))
    mean = statistics.mean(fracs)
    se_mean = statistics.stdev(fracs) / math.sqrt(len(fracs))
    med = statistics.median(fracs)
    if major:
        cm = statistics.mean(major)
        cse = (statistics.stdev(major) / math.sqrt(len(major))
               if len(major) > 1 else 0.0)
    else:
        cm = cse = float("nan")
    print(f"{label}: reps={len(fracs)} p_major={p_major:.4f} (SE {se_p:.4f}) "
          f"cond_major_mean={cm:.4f} (SE {cse:.4f}, n_major={len(major)}) "
          f"uncond_mean={mean:.4f} (SE {se_mean:.4f}) median={med:.4f} "
          f"mean_total_count={statistics.mean(totals):.2f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    reps = 30 if smoke else 600
    print(f"theory z={final_size_z(R0):.4f} "
          f"nb_survival k=0.25 {nb_survival(R0, 0.25):.4f} "
          f"k=1 {nb_survival(R0, 1.0):.4f} k=4 {nb_survival(R0, 4.0):.4f}",
          flush=True)
    conds = [
        ("k=0.25", lambda rng: sir_gamma(0.25, rng), 156001),
        ("k=1", lambda rng: sir_gamma(1.0, rng), 156101),
        ("k=4", lambda rng: sir_gamma(4.0, rng), 156201),
        ("k=0.25 I0=10 robustness",
         lambda rng: sir_gamma(0.25, rng, i0=10), 156301),
        ("k=4 altseed", lambda rng: sir_gamma(4.0, rng), 777156),
    ]
    for label, fn, base in conds:
        r = 200 if (not smoke and "altseed" in label) else reps
        totals = [fn(random.Random(base + j)) for j in range(r)]
        summarize(label, totals)


if __name__ == "__main__":
    main()

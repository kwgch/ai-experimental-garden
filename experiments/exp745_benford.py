"""exp745: Benford leading-digit asymmetry (transfer K x D).

K = systematic asymmetry surviving conditioning (exp729), D = finite-size /
boundary effects (exp737). Substrate: leading digits. Exact decade sums for
exponential / Pareto / lognormal, analytic Benford, plus simulation checks
with mean/median digit summaries.
"""
import math
import random
import statistics

BENFORD = [math.log10(1 + 1 / d) for d in range(1, 10)]


def leading_digit(x):
    if x <= 0:
        raise ValueError("x must be positive")
    m = x / 10 ** math.floor(math.log10(x))
    d = int(m)
    return min(d, 9)


def tv(p, q=BENFORD):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def mean_digit(p):
    return sum((d + 1) * p[d] for d in range(9))


def median_digit(p):
    c = 0.0
    for d in range(9):
        c += p[d]
        if c >= 0.5:
            return d + 1
    return 9


def decade_probs(cdf, lo_k=-12, hi_k=14):
    """P(leading digit d) from a CDF by summing decade intervals."""
    p = []
    for d in range(1, 10):
        total = 0.0
        for k in range(lo_k, hi_k):
            total += cdf((d + 1) * 10.0 ** k) - cdf(d * 10.0 ** k)
        p.append(total)
    return p


def exp_probs(mean=1.0):
    return decade_probs(lambda x: 1 - math.exp(-x / mean) if x > 0 else 0.0)


def pareto_probs(alpha, xmin=1.0):
    def cdf(x):
        return 0.0 if x < xmin else 1 - (xmin / x) ** alpha
    return decade_probs(cdf)


def lognormal_probs(sigma, median=1.0):
    mu = math.log(median)
    def cdf(x):
        if x <= 0:
            return 0.0
        return 0.5 * (1 + math.erf((math.log(x) - mu) / (sigma * math.sqrt(2))))
    return decade_probs(cdf)


def sim_digits(gen, reps, rng):
    counts = [0] * 9
    digits = []
    for _ in range(reps):
        d = leading_digit(gen(rng))
        counts[d - 1] += 1
        digits.append(d)
    p = [c / reps for c in counts]
    return p, statistics.fmean(digits), statistics.median(digits)


def report(name, p):
    ratio = p[0] / p[8] if p[8] > 0 else float("inf")
    print(f"{name}: P1={p[0]:.4f} P9={p[8]:.4f} ratio19={ratio:.3f} "
          f"TVben={tv(p):.4f} mean_digit={mean_digit(p):.4f} "
          f"median_digit={median_digit(p)} sum={sum(p):.6f}")
    print("   ", " ".join(f"{x:.4f}" for x in p))


def main():
    reps = 200000
    rng = random.Random(745)
    report("benford_exact", BENFORD)
    # log-uniform [1,1000]: exact Benford; sim check
    p, md, med = sim_digits(lambda r: 10 ** (3 * r.random()), reps, rng)
    report("loguniform_1_1000_sim", p)
    print(f"    sim mean_digit={md:.4f} median={med} SE_P1={math.sqrt(p[0]*(1-p[0])/reps):.4f}")
    # alternative mechanism: linear uniform [0,1000]
    p, md, med = sim_digits(lambda r: 1000 * r.random() + 1e-12, reps, rng)
    report("linear_uniform_0_1000_sim", p)
    print(f"    sim mean_digit={md:.4f} median={med}")
    # exponential mean 1: exact + sim
    report("exponential_mean1_exact", exp_probs(1.0))
    p, md, med = sim_digits(lambda r: r.expovariate(1.0), reps, rng)
    report("exponential_mean1_sim", p)
    print(f"    sim mean_digit={md:.4f} median={med}")
    # Pareto sweep
    for alpha in (0.5, 1.0, 2.0):
        report(f"pareto_xmin1_alpha{alpha}_exact", pareto_probs(alpha))
    # robustness: lognormal sigma
    for sigma in (0.5, 1.0):
        report(f"lognormal_sigma{sigma}_exact", lognormal_probs(sigma))


if __name__ == "__main__":
    main()

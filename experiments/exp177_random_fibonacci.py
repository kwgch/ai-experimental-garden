#!/usr/bin/env python3
"""exp177: random Fibonacci x_{n+1} = x_n +/- x_{n-1}.

Predictions 1080-1086 recorded before running.
Centre check: one trajectory is a product of n random 2x2 matrices
(position count = n steps, no area/multiplicity factor). Summaries
separated: mean log|x_n|/n (typical), median growth, rms growth
(mean x_n^2)^{1/(2n)} (heavy tail: E[x^2] follows Fibonacci growth
sqrt(phi) while typical growth is the Viswanathan constant 1.132),
sd(log|x_n|)/sqrt(n).
Alternative mechanisms: sign cancellation kills growth (exponent 0);
deterministic Fibonacci (log phi = 0.481); rms = typical.
Robustness: p(+) = 0.75 / 0.25 sweep, initial (1,2) vs (1,1),
all-plus and all-minus controls (phi growth / period-6 bounded).
Periodic rescaling tracks log scale so nothing overflows.
"""
import math, random, statistics, sys

def trajectory_logabs(n, p_plus, rng, x0=1.0, x1=1.0):
    """Return log|x_n| for one random Fibonacci trajectory."""
    a, b = x0, x1
    logscale = 0.0
    for step in range(2, n + 1):
        c = b + a if rng.random() < p_plus else b - a
        a, b = b, c
        if step % 100 == 0:
            m = max(abs(a), abs(b))
            if m > 0:
                a, b = a / m, b / m
                logscale += math.log(m)
    if b == 0.0:
        return -math.inf
    return math.log(abs(b)) + logscale

def deterministic(n, sign):
    """sign=+1: Fibonacci; sign=-1: period-6 sequence. Returns x_n."""
    a, b = 1.0, 1.0
    for _ in range(2, n + 1):
        a, b = b, b + sign * a
    return b

def run(n, p_plus, trials, rng, x0=1.0, x1=1.0, label=""):
    logs = [trajectory_logabs(n, p_plus, rng, x0, x1) for _ in range(trials)]
    logs = [v for v in logs if math.isfinite(v)]
    mean = statistics.fmean(logs)
    med = statistics.median(logs)
    sd = statistics.pstdev(logs)
    # log rms via logsumexp of 2*log|x|
    mx = max(logs)
    log_rms = mx + 0.5 * math.log(statistics.fmean(
        [math.exp(2 * (v - mx)) for v in logs]))
    se = sd / math.sqrt(len(logs))
    print(f"{label} n={n} p+={p_plus} trials={len(logs)} "
          f"mean_log_per_n={mean/n:.5f} (SE {se/n:.5f}) "
          f"median_growth={math.exp(med/n):.5f} "
          f"rms_growth={math.exp(log_rms/n):.5f} "
          f"sd_log_sqrt_n={sd/math.sqrt(n):.4f} "
          f"mean_minus_median_log={mean-med:.3f}", flush=True)
    return mean / n

def main():
    smoke = "--smoke" in sys.argv
    rng = random.Random(20261226)
    if smoke:
        run(200, 0.5, 200, rng, label="smoke")
        return
    base = run(2000, 0.5, 4000, rng, label="main")
    run(2000, 0.5, 1500, random.Random(777), label="altseed")
    run(2000, 0.75, 1500, rng, label="robust")
    run(2000, 0.25, 1500, rng, label="robust")
    alt_init = run(2000, 0.5, 1500, rng, x0=1.0, x1=2.0, label="robust-init12")
    print(f"init_diff={abs(alt_init-base):.5f}")
    print(f"control_all_plus_growth={deterministic(60, +1) ** (1/60):.5f} "
          f"phi={(1+math.sqrt(5))/2:.5f}")
    print(f"control_all_minus_x20={deterministic(20, -1):.1f} (period 6, bounded)")

if __name__ == "__main__":
    main()

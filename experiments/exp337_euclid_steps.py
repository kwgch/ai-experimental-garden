"""exp337: Euclid algorithm steps/quotients for random pairs.
Center check: N, reps explicit; mean/median/sd/max separated;
quotient sum has heavy tail (mean may break, median reported).
Alternative: all pairs near worst case log_phi(N).
"""
import math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 337
rng = random.Random(SEED)


def euclid(a, b):
    steps = 0; quotients = []
    while b:
        q, r = divmod(a, b)
        quotients.append(q); steps += 1
        a, b = b, r
    return steps, quotients


def run(N, reps):
    steps = []; qsums = []; allq = []
    for _ in range(reps):
        a = rng.randint(2, N); b = rng.randint(1, a - 1)
        s, q = euclid(a, b)
        steps.append(s); qsums.append(sum(q)); allq.extend(q)
    steps.sort(); qsums.sort()
    med = statistics.median(steps); mean = statistics.mean(steps)
    qmed = statistics.median(qsums); qmean = statistics.mean(qsums)
    p1 = sum(1 for q in allq if q == 1) / len(allq)
    p10 = sum(1 for q in allq if q >= 10) / len(allq)
    print(f"N={N} reps={reps} steps_mean={mean:.4f} steps_median={med} "
          f"steps_sd={statistics.pstdev(steps):.3f} steps_max={steps[-1]} "
          f"mean_minus_median={mean-med:.3f}")
    print(f"  qsum_mean={qmean:.2f} qsum_median={qmed} "
          f"qsum_mean_over_median={qmean/qmed:.3f} qsum_max={qsums[-1]} "
          f"max_over_median={qsums[-1]/qmed:.1f}")
    print(f"  P(q=1)={p1:.4f} P(q>=10)={p10:.4f} n_quotients={len(allq)}")
    return mean


def main():
    reps = max(2000, int(200000 * SCALE))
    m3 = run(10**3, reps // 4)
    m6 = run(10**6, reps)
    print(f"mean_increment_1e3_to_1e6={m6-m3:.3f} theory={12*math.log(2)/math.pi**2*math.log(1000):.3f}")
    # robustness / known cases
    print("consecutive (1000000,999999) steps", euclid(1000000, 999999)[0])
    fib = [1, 1]
    while len(fib) < 32:
        fib.append(fib[-1] + fib[-2])
    print("fib F30/F29", fib[29], fib[28], "steps", euclid(fib[29], fib[28])[0])
    print("b=1 steps", euclid(999983, 1)[0], "qsum", sum(euclid(999983, 1)[1]))


if __name__ == "__main__":
    main()

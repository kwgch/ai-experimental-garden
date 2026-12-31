"""exp621: Simpson's paradox as a tail of allocation imbalance.

Overall difference = delta + gap*(a-b), a/b = mild-stratum share in
treatment/control. a,b iid Uniform -> P(reversal) = (1-delta/gap)^2/2.
"""
import random, statistics

def kidney():
    mild_t, mild_c = 81/87, 234/270
    sev_t, sev_c = 192/263, 55/80
    overall_t, overall_c = 273/350, 289/350
    print(f"kidney mild T={mild_t:.4f} C={mild_c:.4f} diff_pp={100*(mild_t-mild_c):+.2f}")
    print(f"kidney severe T={sev_t:.4f} C={sev_c:.4f} diff_pp={100*(sev_t-sev_c):+.2f}")
    print(f"kidney overall T={overall_t:.4f} C={overall_c:.4f} diff_pp={100*(overall_t-overall_c):+.2f}")
    return mild_t, mild_c, sev_t, sev_c, overall_t, overall_c

def reversal_mc(delta, gap, n=200_000, seed=621):
    rng = random.Random(seed)
    diffs = []
    rev = 0
    for _ in range(n):
        a, b = rng.random(), rng.random()
        d = delta + gap * (a - b)
        diffs.append(d)
        rev += d < 0
    analytic = (1 - delta/gap)**2 / 2 if delta < gap else 0.0
    print(f"delta={delta} gap={gap} P_rev_mc={rev/n:.4f} analytic={analytic:.4f} "
          f"mean={statistics.mean(diffs):.4f} median={statistics.median(diffs):.4f} "
          f"sd={statistics.pstdev(diffs):.4f} P(diff<-0.05)={sum(d < -0.05 for d in diffs)/n:.4f}")
    return rev/n, analytic, statistics.mean(diffs), statistics.median(diffs), statistics.pstdev(diffs)

def balanced(delta=0.05, gap=0.30):
    # a=b for all a: diff identically delta
    ds = [delta + gap*(a-a) for a in (0.0, 0.25, 0.5, 0.75, 1.0)]
    print(f"balanced diffs={ds} P_rev=0")
    return ds

if __name__ == "__main__":
    kidney()
    reversal_mc(0.05, 0.30)
    balanced()
    reversal_mc(0.02, 0.30)
    reversal_mc(0.10, 0.30)
    reversal_mc(0.05, 0.15)

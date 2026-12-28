"""exp342: Collatz odd-block (Syracuse) derivation: v2 distribution, drift, peak tail."""
import math, statistics, sys
from collections import Counter

def v2(x):
    c = 0
    while x % 2 == 0:
        x //= 2; c += 1
    return c

def total_steps_and_peak(n):
    steps = 0; peak = n; x = n
    while x != 1:
        x = 3*x+1 if x % 2 else x//2
        steps += 1; peak = max(peak, x)
    return steps, peak

def syracuse_steps(n):
    # number of odd blocks to reach 1 (n odd start counted per block)
    x = n; blocks = 0
    while x != 1:
        if x % 2 == 0:
            x //= 2; continue
        x = (3*x+1) >> v2(3*x+1); blocks += 1
    return blocks

def run(scale=1.0):
    N = int(10**6 * scale) if scale < 1 else 10**6
    odds = list(range(1, N+1, 2))
    vs = [v2(3*n+1) for n in odds]
    mults = [(3*n+1)/(2**v*n) for n, v in zip(odds, vs)]
    logs = [math.log(m) for m in mults]
    cnt = Counter(vs)
    print(f"N={N} odds={len(odds)}")
    print(f"v2: mean={statistics.mean(vs):.4f} median={statistics.median(vs)} max={max(vs)} "
          f"P(v=1)={cnt[1]/len(vs):.4f} P(v>=5)={sum(1 for v in vs if v>=5)/len(vs):.4f}")
    print("v2_dist:", {k: round(cnt[k]/len(vs), 4) for k in sorted(cnt)[:8]})
    sm=sorted(mults)
    print(f"mult: mean={statistics.mean(mults):.4f} median_interp={statistics.median(mults):.4f} q25={sm[len(sm)//4]:.4f} q75={sm[3*len(sm)//4]:.4f} P(mult>1)={sum(1 for m in mults if m>1)/len(mults):.4f} "
          f"Elog={statistics.mean(logs):.4f} theory_log={math.log(3)-2*math.log(2):.4f}")
    print(f"steps_per_dex_theory={math.log(10)/((2*math.log(2)-math.log(3))/3):.3f}")
    # total steps by decade + peak tail (memoized peak/steps via direct for scale)
    means = {}
    peak_ratios = []
    syr = []
    total = []
    for n in range(1, N+1):
        s, p = total_steps_and_peak(n)
        total.append(s); peak_ratios.append(p/n)
        if n % 2: syr.append(syracuse_steps(n))
    for d in range(3, 7):
        lim = min(10**d, N)
        if 10**d <= N:
            means[d] = statistics.mean(total[:lim])
            print(f"mean_steps_upto_1e{d}={means[d]:.3f}")
    if len(means) >= 2:
        ds = sorted(means); slope = (means[ds[-1]]-means[ds[0]])/(ds[-1]-ds[0])
        print(f"slope_per_dex={slope:.3f}")
    print(f"total_mean={statistics.mean(total):.3f} syracuse_odd_mean={statistics.mean(syr):.3f} "
          f"ratio_total_over_syr_oddmean={statistics.mean(total)/statistics.mean(syr):.3f}")
    # odd-only total for fair ratio
    odd_total = [total[n-1] for n in odds]
    print(f"odd_total_mean={statistics.mean(odd_total):.3f} odd_ratio={statistics.mean(odd_total)/statistics.mean(syr):.3f}")
    for t in (10, 100, 1000, 10000):
        print(f"P(peak_ratio>{t})={sum(1 for r in peak_ratios if r>t)/len(peak_ratios):.6f}")
    print(f"peak_ratio median={statistics.median(peak_ratios):.3f} mean={statistics.mean(peak_ratios):.3f} max={max(peak_ratios):.1f}")

if __name__ == "__main__":
    run(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)

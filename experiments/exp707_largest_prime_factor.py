#!/usr/bin/env python3
"""exp707: largest prime factor of a random integer.

Dickman's rho governs log P+(n)/log x, not P+(n)/x.  Exact linear sieve
over n in [2, x] for x = 10^6 and 10^7, plus GEM(1) stick-breaking
(Poisson-Dirichlet(1), the largest-cycle-fraction limit for permutations)
as the alternative mechanism where the same Dickman law lives on the
linear scale.
"""
import math
import random
import statistics
import sys
from array import array


def sieve(N):
    """Linear sieve: returns (spf, lpf, omega) arrays indexed by n."""
    spf = array("I", bytes(4 * (N + 1)))
    lpf = array("I", bytes(4 * (N + 1)))
    omega = bytearray(N + 1)
    composite = bytearray(N + 1)
    primes = []
    for i in range(2, N + 1):
        if not composite[i]:
            primes.append(i)
            spf[i] = i
            lpf[i] = i
            omega[i] = 1
        si = spf[i]
        li = lpf[i]
        oi = omega[i]
        for p in primes:
            v = i * p
            if v > N:
                break
            composite[v] = 1
            spf[v] = p
            lpf[v] = li if li > p else p
            omega[v] = oi if p == si else oi + 1
            if p == si:
                break
    return spf, lpf, omega


def aggregates(spf, lpf, omega, x):
    """Exact aggregates over n in [2, x]."""
    lx = math.log(x)
    sqrtx = math.isqrt(x)
    cbrtx = round(x ** (1.0 / 3.0))
    while (cbrtx + 1) ** 3 <= x:
        cbrtx += 1
    while cbrtx ** 3 > x:
        cbrtx -= 1
    cnt = x - 1
    sum_log_ratio = 0.0
    sum_frac = 0.0
    sum_spf = 0
    sum_omega = 0
    sum_omega2 = 0
    gt_sqrt = 0
    gt_cbrt = 0
    spf2 = 0
    omega_counts = {}
    lpf_freq = array("I", bytes(4 * (x + 1)))
    log = math.log
    for n in range(2, x + 1):
        p = lpf[n]
        sum_log_ratio += log(p) / lx
        sum_frac += p / x
        s = spf[n]
        sum_spf += s
        if s == 2:
            spf2 += 1
        o = omega[n]
        sum_omega += o
        sum_omega2 += o * o
        omega_counts[o] = omega_counts.get(o, 0) + 1
        if p > sqrtx:
            gt_sqrt += 1
        if p > cbrtx:
            gt_cbrt += 1
        lpf_freq[p] += 1
    # exact median of lpf via cumulative frequencies (median is small)
    need = (cnt + 1) // 2
    cum = 0
    med_lpf = None
    for v in range(2, x + 1):
        cum += lpf_freq[v]
        if cum >= need:
            med_lpf = v
            break
    # median omega / spf from counts
    cum = 0
    med_omega = None
    for o in sorted(omega_counts):
        cum += omega_counts[o]
        if cum >= need:
            med_omega = o
            break
    mean_omega = sum_omega / cnt
    var_omega = sum_omega2 / cnt - mean_omega ** 2
    return {
        "x": x,
        "mean_log_ratio": sum_log_ratio / cnt,
        "median_lpf": med_lpf,
        "median_log_ratio": log(med_lpf) / lx,
        "median_frac": med_lpf / x,
        "mean_frac": sum_frac / cnt,
        "p_gt_sqrt": gt_sqrt / cnt,
        "p_gt_cbrt": gt_cbrt / cnt,
        "omega_mean": mean_omega,
        "omega_sd": math.sqrt(var_omega),
        "omega_median": med_omega,
        "omega1_share": omega_counts.get(1, 0) / cnt,
        "spf_mean": sum_spf / cnt,
        "spf_median": 2 if spf2 >= need else None,
        "spf2_share": spf2 / cnt,
    }


def gem_max(reps=20000, seed=707):
    """Largest stick of GEM(1): V_i ~ Uniform, stick = remaining * V_i."""
    rng = random.Random(seed)
    out = []
    for _ in range(reps):
        remaining = 1.0
        best = 0.0
        while remaining > 1e-5:
            v = rng.random()
            stick = remaining * v
            if stick > best:
                best = stick
            remaining *= 1.0 - v
        out.append(best)
    return out


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    spf, lpf, omega = sieve(N)
    for x in sorted({min(N, 1_000_000), N}):
        a = aggregates(spf, lpf, omega, x)
        print(f"x={a['x']} mean_log_ratio={a['mean_log_ratio']:.5f} "
              f"median_lpf={a['median_lpf']} median_log_ratio={a['median_log_ratio']:.5f} "
              f"mean_frac={a['mean_frac']:.5f} median_frac={a['median_frac']:.6f} "
              f"mean/median_frac={a['mean_frac']/a['median_frac']:.2f}")
        print(f"  P(P+>sqrt)={a['p_gt_sqrt']:.5f} P(P+>cbrt)={a['p_gt_cbrt']:.5f} "
              f"omega mean={a['omega_mean']:.5f} sd={a['omega_sd']:.5f} "
              f"median={a['omega_median']} omega1_share={a['omega1_share']:.5f}")
        print(f"  spf mean={a['spf_mean']:.1f} median={a['spf_median']} "
              f"spf2_share={a['spf2_share']:.5f} mean/median_spf={a['spf_mean']/2:.0f}")
    g = gem_max()
    se = statistics.stdev(g) / math.sqrt(len(g))
    print(f"GEM(1) max stick reps={len(g)} mean={statistics.mean(g):.5f} "
          f"se={se:.5f} median={statistics.median(g):.5f} "
          f"sd={statistics.stdev(g):.5f}")


if __name__ == "__main__":
    main()

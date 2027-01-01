#!/usr/bin/env python3
"""exp708 (follow-up to 707): smooth proportions, second-largest prime
factor, omega-conditional largest factor, and who pays for mean spf.
Exact linear sieve over n in [2, 3*10^6].
"""
import math
import sys
from array import array


def sieve2(N):
    """Linear sieve with spf, lpf, second-largest prime factor, omega."""
    spf = array("I", bytes(4 * (N + 1)))
    lpf = array("I", bytes(4 * (N + 1)))
    lpf2 = array("I", bytes(4 * (N + 1)))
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
            lpf[v] = li
            # Distinct prime factors: p <= spf(i) is the smallest factor
            # added. Top two unchanged when omega(i) >= 2; if i is prime
            # q > p, second-largest is p; if q == p (prime power) there
            # is no second distinct factor.
            lpf2[v] = lpf2[i] if oi >= 2 else (p if p < li else 0)
            omega[v] = oi if p == si else oi + 1
            if p == si:
                break
    return spf, lpf, lpf2, omega, primes


def aggregates(spf, lpf, lpf2, omega, primes, x):
    lx = math.log(x)
    cnt = x - 1
    bounds = {u: x ** (1.0 / u) for u in (2, 3, 4)}
    smooth = {u: 0 for u in bounds}
    sum_y2 = 0.0
    y1y2_gt = 0
    cond = {}  # omega bucket -> [count, sum Y1]
    spf_gt100 = 0
    sum_spf = 0
    lpf2_freq = array("I", bytes(4 * (x + 1)))
    log = math.log
    for n in range(2, x + 1):
        p = lpf[n]
        for u, b in bounds.items():
            if p <= b:
                smooth[u] += 1
        q = lpf2[n]
        y1 = log(p) / lx
        y2 = log(q) / lx if q >= 2 else 0.0
        sum_y2 += y2
        if y1 + y2 > 0.9:
            y1y2_gt += 1
        o = omega[n]
        bucket = o if o < 3 else 3
        c = cond.setdefault(bucket, [0, 0.0])
        c[0] += 1
        c[1] += y1
        s = spf[n]
        sum_spf += s
        if s > 100:
            spf_gt100 += 1
        lpf2_freq[q] += 1
    need = (cnt + 1) // 2
    cum = 0
    med_lpf2 = None
    for v in range(0, x + 1):
        cum += lpf2_freq[v]
        if cum >= need:
            med_lpf2 = v
            break
    prime_sum = sum(primes)
    return {
        "x": x,
        "smooth": {u: smooth[u] / cnt for u in bounds},
        "y2_mean": sum_y2 / cnt,
        "y2_median_lpf2": med_lpf2,
        "y2_median": (log(med_lpf2) / lx) if med_lpf2 and med_lpf2 >= 2 else 0.0,
        "p_y1y2_gt_09": y1y2_gt / cnt,
        "cond_y1": {b: (c[0] / cnt, c[1] / c[0]) for b, c in sorted(cond.items())},
        "p_spf_gt100": spf_gt100 / cnt,
        "spf_mean": sum_spf / cnt,
        "prime_share_spf_mean": (prime_sum / cnt) / (sum_spf / cnt),
    }


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
    spf, lpf, lpf2, omega, primes = sieve2(N)
    a = aggregates(spf, lpf, lpf2, omega, primes, N)
    print(f"x={a['x']} smooth u2={a['smooth'][2]:.5f} u3={a['smooth'][3]:.5f} "
          f"u4={a['smooth'][4]:.5f} (rho 0.30685/0.04861/0.00491)")
    print(f"  Y2 mean={a['y2_mean']:.5f} median_lpf2={a['y2_median_lpf2']} "
          f"Y2 median={a['y2_median']:.5f} P(Y1+Y2>0.9)={a['p_y1y2_gt_09']:.5f}")
    for b, (share, mean_y1) in a["cond_y1"].items():
        label = f"omega={b}" if b < 3 else "omega>=3"
        print(f"  {label} share={share:.5f} mean_Y1={mean_y1:.5f}")
    print(f"  P(spf>100)={a['p_spf_gt100']:.5f} spf_mean={a['spf_mean']:.1f} "
          f"prime_share_of_spf_mean={a['prime_share_spf_mean']:.5f}")


if __name__ == "__main__":
    main()

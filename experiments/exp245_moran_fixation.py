"""Exp245: Moran process fixation probability and absorption time.

Embedded chain: at state i (count of type A), Moran up/down probabilities
have ratio r (fitness ratio), so conditional on a change, up prob q=r/(r+1)
independent of i: a biased random walk. Exact fixation u=(1-r^-i)/(1-r^-n).
Wright-Fisher contrast: p' = p(1+s)/(1+s p), next count ~ Binomial(n, p').
Absorption time (neutral, i=n/2): sum of expected waiting times along the
embedded walk (Rao-Blackwellised); mean waiting at i is n^2/(2 i (n-i)).
"""
import math
import random
import statistics
import sys


def fixation_exact(r, i, n):
    if r == 1.0:
        return i / n
    return (1.0 - r ** -i) / (1.0 - r ** -n)


def moran_fixation(rng, r, i, n, trials):
    q = r / (r + 1.0)
    fixed = 0
    for _ in range(trials):
        x = i
        while 0 < x < n:
            x += 1 if rng.random() < q else -1
        if x == n:
            fixed += 1
    return fixed / trials


def wf_fixation(rng, s, i, n, trials):
    fixed = 0
    for _ in range(trials):
        x = i
        while 0 < x < n:
            p = x / n
            pp = p * (1.0 + s) / (1.0 + s * p)
            x = rng.binomialvariate(n, pp)
        if x == n:
            fixed += 1
    return fixed / trials


def absorption_times(rng, n, trials):
    """Neutral Moran from i=n/2; expected-wait sum along embedded walk."""
    out = []
    for _ in range(trials):
        x = n // 2
        t = 0.0
        while 0 < x < n:
            t += n * n / (2.0 * x * (n - x))
            x += 1 if rng.random() < 0.5 else -1
        out.append(t)
    return out


def report(label, est, trials, theory):
    se = math.sqrt(max(est * (1 - est), 1e-12) / trials)
    print(f"{label}: est={est:.5f} SE={se:.5f} theory={theory:.5f} "
          f"diff_in_SE={(est - theory) / se:+.2f}", flush=True)


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    trials = int(20000 * scale)
    rng = random.Random(245001)
    for (r, i, n) in [(1.1, 1, 100), (1.0, 10, 100), (0.9, 50, 100),
                      (1.1, 50, 100), (1.01, 1, 100), (1.1, 1, 400),
                      (1.0, 1, 100)]:
        est = moran_fixation(rng, r, i, n, trials)
        report(f"Moran r={r} i={i} n={n} trials={trials}", est, trials,
               fixation_exact(r, i, n))
    # alternate seed for headline
    rng2 = random.Random(245002)
    est = moran_fixation(rng2, 1.1, 1, 100, trials)
    report("Moran r=1.1 i=1 n=100 alt-seed", est, trials,
           fixation_exact(1.1, 1, 100))
    est = wf_fixation(rng, 0.1, 1, 100, trials)
    report("WF s=0.1 i=1 n=100", est, trials, 1 - math.exp(-0.2))
    est = wf_fixation(rng, 0.0, 10, 100, trials)
    report("WF neutral i=10 n=100", est, trials, 0.1)
    tt = absorption_times(rng, 100, int(4000 * scale))
    print(f"absorption neutral i=50 n=100: mean={statistics.mean(tt):.1f} "
          f"median={statistics.median(tt):.1f} sd={statistics.pstdev(tt):.1f} "
          f"theory_mean={10000 * math.log(2):.1f} trials={len(tt)}",
          flush=True)


if __name__ == "__main__":
    main()
